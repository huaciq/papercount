"""Repackage the regions algorithm with the supplied unsigned PyInstaller 3.11 worker."""
import argparse
import hashlib
import importlib.util
import marshal
from pathlib import Path
import struct
import sys
import zipfile
import zlib
from io import BytesIO

COOKIE=struct.Struct("!8sIIII64s")
ENTRY=struct.Struct("!IIIIBc")
MAGIC=b'MEI\x0c\x0b\n\x0b\x0e'
BASE="c671e5415bd1ecc4c866dbca3652a72677be47d9de5017f832ddbd9da640c821"
ENTRYPOINT = """
from worker import main

def load_regions_detector():
    from paper_regions_counter import RegionsDetector
    detector = RegionsDetector()
    return 'regions_generic_v1', detector.detect

if __name__ == '__main__':
    raise SystemExit(main(load_regions_detector))
"""
def digest(data):
    return hashlib.sha256(data).hexdigest()

def load_wheel(path):
    if path.suffix=='.whl':
        return path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        checksum,name=archive.read("SHA256SUMS.txt").decode().split()
        wheel=archive.read(name)
        if digest(wheel)!=checksum:
            raise ValueError("wheel SHA256 mismatch")
        return wheel

def rebuild(original,wheel,runtime):
    magic,size,tocpos,toclen,version,lib=COOKIE.unpack(original[-COOKIE.size:])
    if magic!=MAGIC or version!=311 or digest(original)!=BASE:
        raise ValueError('Expected the original 2026-12-10 regions worker')
    base=len(original)-size
    entries=bytearray(original[base+tocpos:base+tocpos+toclen])
    pos=0
    while pos<len(entries):
        length,offset,packed,raw,compression,kind=ENTRY.unpack_from(entries,pos)
        if kind==b's' and entries[pos+ENTRY.size:pos+length].split(b'\0')[0]==b'paper_regions_worker':
            entry_pos,entry_start,entry_size=pos,offset,packed
        if kind==b'z':
            break
        pos+=length
    if pos>=len(entries) or compression or offset+packed!=tocpos:
        raise ValueError('Unexpected archive layout')
    pyz=original[base+offset:base+tocpos]
    if pyz[:8]!=b'PYZ\0'+importlib.util.MAGIC_NUMBER:
        raise ValueError('Python bytecode mismatch')
    index=marshal.loads(pyz[struct.unpack_from('!I',pyz,8)[0]:])
    result=bytearray(pyz[:17])
    modules={}
    for name,(flag,where,n) in index:
        if name=='paper_regions_counter' or name.startswith('paper_regions_counter.'):
            continue
        modules[name]=(flag,len(result),n)
        result.extend(pyz[where:where+n])
    with zipfile.ZipFile(BytesIO(wheel)) as package:
        if 'paper_regions_counter/api.py' not in package.namelist():
            raise ValueError('Missing regions package')
        for path in package.namelist():
            if not path.startswith('paper_regions_counter/'):
                continue
            data=package.read(path)
            if not path.endswith('.py'):
                if (runtime/'_internal'/path).read_bytes()!=data:
                    raise ValueError('Runtime data differs: '+path)
                continue
            is_package=path.endswith('/__init__.py')
            name=path.removesuffix('/__init__.py') if is_package else path[:-3]
            name=name.replace('/','.')
            chunk=zlib.compress(marshal.dumps(compile(data,path,'exec',dont_inherit=True)),6)
            modules[name]=(int(is_package),len(result),len(chunk))
            result.extend(chunk)
    struct.pack_into('!I',result,8,len(result))
    result.extend(marshal.dumps(sorted(modules.items())))
    if entry_start+entry_size!=offset:
        raise ValueError("Unexpected worker script layout")
    script=marshal.dumps(compile(ENTRYPOINT,'paper_regions_worker.py','exec'))
    compressed=zlib.compress(script)
    struct.pack_into('!II',entries,entry_pos+8,len(compressed),len(script))
    struct.pack_into('!III',entries,pos+4,entry_start+len(compressed),len(result),len(result))
    change=len(result)-packed+len(compressed)-entry_size
    end=COOKIE.pack(magic,size+change,tocpos+change,toclen,version,lib)
    return original[:base+entry_start]+compressed+result+entries+end

if __name__=='__main__':
    if sys.version_info[:2]!=(3,11):
        raise SystemExit('Requires Python 3.11')
    parser=argparse.ArgumentParser()
    parser.add_argument('api',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    wheel=load_wheel(args.api)
    print('wheel SHA256',digest(wheel))
    exe='paper_regions_worker.exe'
    data=rebuild((args.baseline/exe).read_bytes(),wheel,args.baseline)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/exe).write_bytes(data)
    package=args.output/'paper_regions_update.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('special_counter/'+exe,data)
    with zipfile.ZipFile(package) as archive:
        assert archive.read('special_counter/'+exe)==data and archive.testzip() is None
    print('worker SHA256',digest(data))
