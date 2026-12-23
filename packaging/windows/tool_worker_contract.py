"""Inspect the standalone worker's PE imports without executing its code."""
import struct

# Exact checked-in source inputs, including the full original MIT license.
TOOL_RESOURCES = (
    ('vendor/nlohmann/json.hpp', 'resources/tool-evolution/nlohmann/json.hpp',
     ('f9ce5c0a1ac99e20ef92daeb60eb571e2146988daa553ac0269755348843efd7',
      '08f19bbcc66ff3082f5caf58867b1232987dba98d82e2b29d870722fce42776b')),
    ('docs/rdna2/windows-release/licenses/nlohmann-json-LICENSE.txt',
     'resources/tool-evolution/nlohmann/LICENSE.txt',
     ('b9715282b2f1db1359a919bb3a542dd4362fd9e38ae72d421367eb11abe62eec',
      '46a65cffd1ea955132d95a8dd921640714a8d6b537d2e4e482d31145ae95b603')),
)


def validate_worker_image(data):
    def u16(offset):
        return struct.unpack_from('<H', data, offset)[0]

    def u32(offset):
        return struct.unpack_from('<I', data, offset)[0]

    try:
        pe = u32(0x3c)
        if data[:2] != b'MZ' or data[pe:pe + 4] != b'PE\0\0':
            raise ValueError('Invalid tool worker PE signature')
        optional = pe + 24
        magic = u16(optional)
        if magic not in (0x10b, 0x20b):
            raise ValueError('Invalid tool worker PE optional header')
        directories = optional + (112 if magic == 0x20b else 96)
        sections = optional + u16(pe + 20)

        def offset(rva):
            for index in range(u16(pe + 6)):
                section = sections + index * 40
                start, size, raw = u32(section + 12), u32(section + 16), u32(section + 20)
                if start <= rva < start + size:
                    return raw + rva - start
            raise ValueError('Invalid tool worker PE RVA')

        # Delayed imports would otherwise bypass the closure restriction.
        if u32(directories + 13 * 8) or u32(directories + 13 * 8 + 4):
            raise ValueError('Tool worker must not use delayed imports')
        imports = set()
        descriptor = offset(u32(directories + 8))
        for _ in range(256):
            if data[descriptor:descriptor + 20] == bytes(20):
                break
            name = offset(u32(descriptor + 12))
            end = data.index(b'\0', name, name + 256)
            imports.add(data[name:end].decode('ascii').lower())
            descriptor += 20
        else:
            raise ValueError('Excessive tool worker imports')
        allowed = {'kernel32.dll', 'advapi32.dll', 'bcrypt.dll', 'ntdll.dll'}
        if not imports or imports - allowed:
            raise ValueError('Tool worker is not standalone CPU-only: ' + ', '.join(sorted(imports - allowed)))
        return sorted(imports)
    except (IndexError, struct.error, UnicodeError) as exc:
        raise ValueError('Malformed tool worker PE image') from exc
