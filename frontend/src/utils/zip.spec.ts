import { describe, expect, it } from 'vitest';
import { crc32, createZip } from './zip';

describe('crc32', () => {
  it('matches the standard check value', () => {
    expect(crc32(new TextEncoder().encode('123456789'))).toBe(0xcbf43926);
  });
});

describe('createZip', () => {
  it('writes stored files that a zip reader can list and read back', async () => {
    const files = [
      { name: 'frames/before-01.jpg', data: new Uint8Array([1, 2, 3, 4]) },
      { name: 'result.json', data: new TextEncoder().encode('{"verdict":"clear"}') },
    ];
    const bytes = new Uint8Array(await createZip(files).arrayBuffer());
    const view = new DataView(bytes.buffer);
    // End of central directory: 2 entries, pointing at a central directory of 2 headers.
    const end = bytes.length - 22;
    expect(view.getUint32(end, true)).toBe(0x06054b50);
    expect(view.getUint16(end + 10, true)).toBe(2);
    let at = view.getUint32(end + 16, true);
    const names: string[] = [];
    for (let i = 0; i < 2; i++) {
      expect(view.getUint32(at, true)).toBe(0x02014b50);
      const nameLength = view.getUint16(at + 28, true);
      const local = view.getUint32(at + 42, true);
      const size = view.getUint32(at + 20, true);
      const name = new TextDecoder().decode(bytes.slice(at + 46, at + 46 + nameLength));
      names.push(name);
      // The local header holds the same name and the data, whose CRC matches.
      expect(view.getUint32(local, true)).toBe(0x04034b50);
      const data = bytes.slice(local + 30 + nameLength, local + 30 + nameLength + size);
      expect(crc32(data)).toBe(view.getUint32(at + 16, true));
      expect(Array.from(data)).toEqual(Array.from(files[i].data));
      at += 46 + nameLength;
    }
    expect(names).toEqual(['frames/before-01.jpg', 'result.json']);
  });
});
