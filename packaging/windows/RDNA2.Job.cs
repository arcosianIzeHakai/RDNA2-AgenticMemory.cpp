// SPDX-License-Identifier: MIT
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
namespace RDNA2Portable {
 public sealed class OwnedJob : IDisposable {
  [StructLayout(LayoutKind.Sequential)] struct Basic {public long processTime,jobTime;public uint flags;public UIntPtr minWs,maxWs;public uint active;public UIntPtr affinity;public uint priority,scheduling;}
  [StructLayout(LayoutKind.Sequential)] struct IO {public ulong a,b,c,d,e,f;}
  [StructLayout(LayoutKind.Sequential)] struct Extended {public Basic basic;public IO io;public UIntPtr processMemory,jobMemory,peakProcess,peakJob;}
  [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr security,string name);
  [DllImport("kernel32.dll",SetLastError=true)] static extern bool SetInformationJobObject(IntPtr job,int kind,ref Extended value,uint size);
  [DllImport("kernel32.dll",SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
  [DllImport("kernel32.dll",SetLastError=true)] static extern bool QueryInformationJobObject(IntPtr job,int kind,IntPtr value,uint size,out uint length);
  [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
  IntPtr handle;
  public OwnedJob(ulong affinity) {
   handle=CreateJobObject(IntPtr.Zero,null);if(handle==IntPtr.Zero)throw new Win32Exception();
   var value=new Extended();value.basic.flags=0x2000|0x10|0x20;value.basic.affinity=new UIntPtr(affinity);value.basic.priority=0x4000;
   if(!SetInformationJobObject(handle,9,ref value,(uint)Marshal.SizeOf(typeof(Extended)))){int error=Marshal.GetLastWin32Error();Dispose();throw new Win32Exception(error);}
  }
  public void Assign(IntPtr process){if(!AssignProcessToJobObject(handle,process))throw new Win32Exception();}
  public int[] ProcessIds(){IntPtr data=Marshal.AllocHGlobal(65536);try{uint length;if(!QueryInformationJobObject(handle,3,data,65536,out length))throw new Win32Exception();int count=Marshal.ReadInt32(data,4);if(count<0||count>(65536-8)/IntPtr.Size)throw new InvalidOperationException("Invalid owned job process list");var result=new int[count];for(int i=0;i<count;i++)result[i]=checked((int)Marshal.ReadIntPtr(data,8+i*IntPtr.Size).ToInt64());return result;}finally{Marshal.FreeHGlobal(data);}}
  public void Dispose(){if(handle!=IntPtr.Zero){CloseHandle(handle);handle=IntPtr.Zero;}}
 }
}
