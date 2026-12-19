"""Build and stage the Apple Silicon runtime from the pinned Spark llama.cpp source."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
COMMIT = '4a3635c32fc9f044c2bde9ebeabf50c7e1ec5991'
BASE_VARIANTS_PATH = HERE/'base-variants.json'


def run(*args, **options):
    return subprocess.run(args, check=True, **options)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llama-source', type=Path, required=True, help='Local clone containing the pinned commit')
    parser.add_argument('--base-model', type=Path, required=True, help='Canonical external Spark 1.7B GGUF')
    parser.add_argument('--output', type=Path, default=HERE/'darwin-arm64', help='New runtime directory')
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ('Darwin', 'arm64'):
        parser.error('Run the build using a native arm64 Python on Apple Silicon macOS')
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Choose an unused runtime directory: {output}')
    base_variants = json.loads(BASE_VARIANTS_PATH.read_text('utf-8'))
    allowed_bases = {digest for variants in base_variants.values() for digest in variants}
    if sha(args.base_model) not in allowed_bases:
        parser.error('Base GGUF does not match an approved Spark X2.6 1.7B variant')
    source = args.llama_source.resolve()
    git = ['git', '-C', str(source)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='spark-native-', dir=output.parent) as temp:
        work = Path(temp)
        # Archive only the pinned source tree, so unrelated checkout changes are irrelevant.
        tar = work/'source.tar'
        run(*git, 'archive', '--format=tar', f'--output={tar}', COMMIT)
        clean = work/'llama'
        clean.mkdir()
        run('tar', '-xf', str(tar), '-C', str(clean))
        run('git', 'init', '--quiet', cwd=clean)
        patch = HERE/'spark-feature-only.patch'
        run('git', 'apply', '--check', str(patch), cwd=clean)
        run('git', 'apply', str(patch), cwd=clean)
        build = work/'build'
        run('cmake', '-S', str(HERE), '-B', str(build),
            '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_OSX_ARCHITECTURES=arm64',
            f'-DSPARK_LLAMA_SOURCE={clean}', '-DGGML_METAL=ON',
            '-DGGML_METAL_EMBED_LIBRARY=ON', '-DGGML_CUDA=OFF', '-DGGML_VULKAN=OFF')
        run('cmake', '--build', str(build), '--config', 'Release', '--parallel', '4')
        stage = work/'runtime'
        stage.mkdir()
        manifest = dict(platform='darwin-arm64', llama_commit=COMMIT, base_gguf_variants=base_variants)
        for name in ('backbone', 'head'):
            filename = f'libspark17_{name}.dylib'
            target = stage/filename
            shutil.copy2(build/'runtime'/filename, target)
            arch = run('lipo', '-archs', str(target), capture_output=True, text=True).stdout.strip()
            if arch != 'arm64':
                raise RuntimeError(f'{filename} has unexpected architecture {arch!r}')
            dependencies = run('otool', '-L', str(target), capture_output=True, text=True).stdout.splitlines()[1:]
            load_names = [line.strip().split(' (compatibility version ', 1)[0] for line in dependencies]
            allowed = ('/usr/lib/', '/System/Library/', '@rpath/libspark17_', '@loader_path/libspark17_')
            if any(not name.startswith(allowed) for name in load_names):
                raise RuntimeError(f'{filename} depends on an unstaged library: {load_names}')
            manifest[f'{name}_dylib_sha256'] = sha(target)
        (stage/'runtime-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', 'utf8')
        stage.rename(output)
    print(output)


if __name__ == '__main__':
    main()
