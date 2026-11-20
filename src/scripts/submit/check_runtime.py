"""Run under offline_exec.py after the 200+1 replay. No training or calibration."""

import argparse
import errno
import json
import os
import platform
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    root = args.package.resolve()
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_STREAM): pass
        except OSError as exc:
            if exc.errno != errno.EPERM: raise
        else: raise RuntimeError('IP sockets must be denied by the kernel for this check')
    from packaging.requirements import Requirement
    lock = root / 'pyproject.toml'
    if not lock.is_file():
        lock = root / '03-运行说明/pyproject.toml'
    if lock.is_file():
        import tomllib
        project = tomllib.loads(lock.read_text(encoding='utf-8'))
        dependency_lines = project['project']['dependencies']
        for line in dependency_lines:
            r = Requirement(line)
            if (not r.marker or r.marker.evaluate()) and not r.specifier.contains(version(r.name), prereleases=True):
                raise RuntimeError(f'dependency differs from lock: {r.name}')
    code=root/'01-代码/inference'; d=root/'04-自测数据与结果'; files=d/'images'
    expected=json.loads((d/'results/single_predictions.json').read_bytes())['predictions']
    # Repeat two known bytes in another directory, under new names and in the reverse lexical order.
    source=['selftest_001.png','selftest_002.jpg']; renamed=['子目录/末.PNG','a.JPEG']
    with tempfile.TemporaryDirectory(prefix='finals-path-') as tmp:
        w=Path(tmp); images=w/'图像'; (images/'子目录').mkdir(parents=True)
        for s,n in zip(source,renamed): shutil.copyfile(files/s,images/n)
        result=w/'fresh.json'; cmd=[sys.executable,'-B',str(code/'infer_directory.py'),'--input',str(images),'--output',str(result)]
        subprocess.run(cmd,check=True,cwd=w)
        got=json.loads(result.read_bytes())['predictions']
        if got!={n:expected[s] for s,n in zip(source,renamed)}: raise RuntimeError('relocation/order/subset changed predictions')
        result.unlink(); (images/'bad.png').write_bytes(b'corrupt image')
        failed=subprocess.run(cmd,cwd=w,capture_output=True,text=True)
        if failed.returncode==0 or result.exists() or 'bad.png' not in failed.stderr:
            raise RuntimeError('corrupt input did not produce an explicit failure with no partial output')
    sys.path.insert(0,str(code))
    from predictor import Detector
    import torch
    torch.cuda.init(); torch.cuda.reset_peak_memory_stats(); model=Detector()
    for s in source:
        if model.predict(files/s)!=expected[s]: raise RuntimeError(f'process/device mismatch for {s}')
    props=torch.cuda.get_device_properties(0)
    report={'python':platform.python_version(),'os':platform.freedesktop_os_release().get('PRETTY_NAME'),
            'framework':str(torch.__version__),'cuda':torch.version.cuda,'gpu':props.name,'gpu_total_bytes':props.total_memory,
            'two_image_peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
            'two_image_peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'host_physical_ram_bytes':os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES'),
            'ipv4_ipv6_kernel_blocked':True,'relocation_subset_reverse_order':True,'corrupt_input_rejected':True}
    with args.out.open('x',encoding='utf-8') as out: json.dump(report,out,ensure_ascii=False,indent=2);out.write('\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__': main()
