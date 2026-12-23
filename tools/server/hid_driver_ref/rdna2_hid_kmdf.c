/*
 * rdna2_hid_kmdf.c - Reference KMDF Virtual HID Injection Driver Skeleton
 *
 * NOTE: Reference kernel-mode driver only (built with WDK / KMDF + VHF).
 *       NOT compiled into the usermode llama-server executable.
 *
 * Architecture:
 *   - Registers a Virtual HID Framework (VHF) device exposing a mouse + keyboard
 *     HID Report Descriptor (Report ID 1 = Mouse, Report ID 2 = Keyboard).
 *   - Accepts authenticated usermode IOCTL_RDNA2_HID_INJECT requests on a
 *     restricted WDF I/O queue (Admin/Service ACL enforced in INF SDDL) and
 *     submits synthetic HID input reports via VhfReadReportSubmit().
 */

#include <ntddk.h>
#include <wdf.h>
#include <vhf.h>

#define IOCTL_RDNA2_HID_INJECT \
    CTL_CODE(FILE_DEVICE_UNKNOWN, 0x801, METHOD_BUFFERED, FILE_WRITE_ACCESS)

#define RDNA2_REPORT_ID_MOUSE    1
#define RDNA2_REPORT_ID_KEYBOARD 2

#pragma pack(push, 1)
typedef struct _RDNA2_HID_INJECT_REQUEST {
    UCHAR  ReportId;     /* 1 = Mouse, 2 = Keyboard */
    union {
        struct {
            UCHAR  Buttons;
            SHORT  DeltaX;
            SHORT  DeltaY;
            CHAR   Wheel;
        } Mouse;
        struct {
            UCHAR  Modifiers;
            UCHAR  Reserved;
            UCHAR  KeyCodes[6];
        } Keyboard;
    } Payload;
} RDNA2_HID_INJECT_REQUEST, *PRDNA2_HID_INJECT_REQUEST;
#pragma pack(pop)

/* Combined Mouse (Report ID 1) + Keyboard (Report ID 2) HID Report Descriptor */
static const UCHAR g_Rdna2HidReportDescriptor[] = {
    /* Mouse collection */
    0x05, 0x01,       /* Usage Page (Generic Desktop) */
    0x09, 0x02,       /* Usage (Mouse) */
    0xA1, 0x01,       /* Collection (Application) */
    0x85, RDNA2_REPORT_ID_MOUSE,
    0x09, 0x01,       /*   Usage (Pointer) */
    0xA1, 0x00,       /*   Collection (Physical) */
    0x05, 0x09,       /*     Usage Page (Buttons) */
    0x19, 0x01,       /*     Usage Minimum (1) */
    0x29, 0x03,       /*     Usage Maximum (3) */
    0x15, 0x00,       /*     Logical Minimum (0) */
    0x25, 0x01,       /*     Logical Maximum (1) */
    0x95, 0x03,       /*     Report Count (3) */
    0x75, 0x01,       /*     Report Size (1) */
    0x81, 0x02,       /*     Input (Data, Var, Abs) */
    0x95, 0x01,       /*     Report Count (1) */
    0x75, 0x05,       /*     Report Size (5) */
    0x81, 0x03,       /*     Input (Const, Var, Abs) */
    0x05, 0x01,       /*     Usage Page (Generic Desktop) */
    0x09, 0x30,       /*     Usage (X) */
    0x09, 0x31,       /*     Usage (Y) */
    0x16, 0x00, 0x80, /*     Logical Minimum (-32768) */
    0x26, 0xFF, 0x7F, /*     Logical Maximum (32767) */
    0x75, 0x10,       /*     Report Size (16) */
    0x95, 0x02,       /*     Report Count (2) */
    0x81, 0x06,       /*     Input (Data, Var, Rel) */
    0x09, 0x38,       /*     Usage (Wheel) */
    0x15, 0x81,       /*     Logical Minimum (-127) */
    0x25, 0x7F,       /*     Logical Maximum (127) */
    0x75, 0x08,       /*     Report Size (8) */
    0x95, 0x01,       /*     Report Count (1) */
    0x81, 0x06,       /*     Input (Data, Var, Rel) */
    0xC0,             /*   End Collection */
    0xC0,             /* End Collection */

    /* Keyboard collection */
    0x05, 0x01,       /* Usage Page (Generic Desktop) */
    0x09, 0x06,       /* Usage (Keyboard) */
    0xA1, 0x01,       /* Collection (Application) */
    0x85, RDNA2_REPORT_ID_KEYBOARD,
    0x05, 0x07,       /*   Usage Page (Keyboard/Keypad) */
    0x19, 0xE0,       /*   Usage Minimum (Left Control) */
    0x29, 0xE7,       /*   Usage Maximum (Right GUI) */
    0x15, 0x00,       /*   Logical Minimum (0) */
    0x25, 0x01,       /*   Logical Maximum (1) */
    0x75, 0x01,       /*   Report Size (1) */
    0x95, 0x08,       /*   Report Count (8) */
    0x81, 0x02,       /*   Input (Data, Var, Abs) */
    0x95, 0x01,       /*   Report Count (1) */
    0x75, 0x08,       /*   Report Size (8) */
    0x81, 0x03,       /*   Input (Const) */
    0x95, 0x06,       /*   Report Count (6) */
    0x75, 0x08,       /*   Report Size (8) */
    0x15, 0x00,       /*   Logical Minimum (0) */
    0x25, 0x65,       /*   Logical Maximum (101) */
    0x19, 0x00,       /*   Usage Minimum (0) */
    0x29, 0x65,       /*   Usage Maximum (101) */
    0x81, 0x00,       /*   Input (Data, Array) */
    0xC0              /* End Collection */
};

typedef struct _RDNA2_DEVICE_CONTEXT {
    VHFHANDLE VhfHandle;
} RDNA2_DEVICE_CONTEXT, *PRDNA2_DEVICE_CONTEXT;

WDF_DECLARE_CONTEXT_TYPE_WITH_NAME(RDNA2_DEVICE_CONTEXT, Rdna2GetDeviceContext)

DRIVER_INITIALIZE DriverEntry;
EVT_WDF_DRIVER_DEVICE_ADD Rdna2EvtDeviceAdd;
EVT_WDF_DEVICE_SELF_MANAGED_IO_INIT Rdna2EvtSelfManagedIoInit;
EVT_WDF_DEVICE_SELF_MANAGED_IO_CLEANUP Rdna2EvtSelfManagedIoCleanup;
EVT_WDF_IO_QUEUE_IO_DEVICE_CONTROL Rdna2EvtIoDeviceControl;

NTSTATUS DriverEntry(_In_ PDRIVER_OBJECT DriverObject, _In_ PUNICODE_STRING RegistryPath) {
    WDF_DRIVER_CONFIG config;
    WDF_DRIVER_CONFIG_INIT(&config, Rdna2EvtDeviceAdd);
    return WdfDriverCreate(DriverObject, RegistryPath, WDF_NO_OBJECT_ATTRIBUTES, &config, WDF_NO_HANDLE);
}

NTSTATUS Rdna2EvtDeviceAdd(_In_ WDFDRIVER Driver, _Inout_ PWDFDEVICE_INIT DeviceInit) {
    UNREFERENCED_PARAMETER(Driver);

    WDF_PNPPOWER_EVENT_CALLBACKS pnpCallbacks;
    WDF_PNPPOWER_EVENT_CALLBACKS_INIT(&pnpCallbacks);
    pnpCallbacks.EvtDeviceSelfManagedIoInit    = Rdna2EvtSelfManagedIoInit;
    pnpCallbacks.EvtDeviceSelfManagedIoCleanup = Rdna2EvtSelfManagedIoCleanup;
    WdfDeviceInitSetPnpPowerEventCallbacks(DeviceInit, &pnpCallbacks);

    WDF_OBJECT_ATTRIBUTES devAttrs;
    WDF_OBJECT_ATTRIBUTES_INIT_CONTEXT_TYPE(&devAttrs, RDNA2_DEVICE_CONTEXT);

    WDFDEVICE device;
    NTSTATUS status = WdfDeviceCreate(&DeviceInit, &devAttrs, &device);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    PRDNA2_DEVICE_CONTEXT ctx = Rdna2GetDeviceContext(device);
    VHF_CONFIG vhfCfg;
    VHF_CONFIG_INIT(&vhfCfg,
        WdfDeviceWdmGetDeviceObject(device),
        sizeof(g_Rdna2HidReportDescriptor),
        (PUCHAR)g_Rdna2HidReportDescriptor);
    vhfCfg.VendorID  = 0x1002;
    vhfCfg.ProductID = 0x73DF;
    vhfCfg.VersionNumber = 0x0001;

    status = VhfCreate(&vhfCfg, &ctx->VhfHandle);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    WDF_IO_QUEUE_CONFIG qCfg;
    WDF_IO_QUEUE_CONFIG_INIT_DEFAULT_QUEUE(&qCfg, WdfIoQueueDispatchSequential);
    qCfg.EvtIoDeviceControl = Rdna2EvtIoDeviceControl;
    return WdfIoQueueCreate(device, &qCfg, WDF_NO_OBJECT_ATTRIBUTES, WDF_NO_HANDLE);
}

NTSTATUS Rdna2EvtSelfManagedIoInit(_In_ WDFDEVICE Device) {
    PRDNA2_DEVICE_CONTEXT ctx = Rdna2GetDeviceContext(Device);
    return VhfStart(ctx->VhfHandle);
}

VOID Rdna2EvtSelfManagedIoCleanup(_In_ WDFDEVICE Device) {
    PRDNA2_DEVICE_CONTEXT ctx = Rdna2GetDeviceContext(Device);
    if (ctx->VhfHandle != WDF_NO_HANDLE) {
        VhfDelete(ctx->VhfHandle, TRUE);
        ctx->VhfHandle = WDF_NO_HANDLE;
    }
}

VOID Rdna2EvtIoDeviceControl(
    _In_ WDFQUEUE Queue,
    _In_ WDFREQUEST Request,
    _In_ size_t OutputBufferLength,
    _In_ size_t InputBufferLength,
    _In_ ULONG IoControlCode) {
    UNREFERENCED_PARAMETER(OutputBufferLength);

    if (IoControlCode != IOCTL_RDNA2_HID_INJECT || InputBufferLength < sizeof(RDNA2_HID_INJECT_REQUEST)) {
        WdfRequestComplete(Request, STATUS_INVALID_PARAMETER);
        return;
    }

    PRDNA2_HID_INJECT_REQUEST reqBuf = NULL;
    NTSTATUS status = WdfRequestRetrieveInputBuffer(Request, sizeof(RDNA2_HID_INJECT_REQUEST), (PVOID *)&reqBuf, NULL);
    if (!NT_SUCCESS(status) || reqBuf == NULL) {
        WdfRequestComplete(Request, STATUS_INVALID_PARAMETER);
        return;
    }

    WDFDEVICE device = WdfIoQueueGetDevice(Queue);
    PRDNA2_DEVICE_CONTEXT ctx = Rdna2GetDeviceContext(device);

    HID_XFER_PACKET packet;
    RtlZeroMemory(&packet, sizeof(packet));
    packet.reportId = reqBuf->ReportId;
    if (reqBuf->ReportId == RDNA2_REPORT_ID_MOUSE) {
        packet.reportBuffer = (PUCHAR)reqBuf;
        packet.reportBufferLen = 7;
    } else if (reqBuf->ReportId == RDNA2_REPORT_ID_KEYBOARD) {
        packet.reportBuffer = (PUCHAR)reqBuf;
        packet.reportBufferLen = 9;
    } else {
        WdfRequestComplete(Request, STATUS_INVALID_PARAMETER);
        return;
    }

    status = VhfReadReportSubmit(ctx->VhfHandle, &packet);
    WdfRequestComplete(Request, status);
}
