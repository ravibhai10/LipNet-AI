from pathlib import Path

def main():
    root = Path('dataset')
    if not root.exists():
        print('No dataset/ folder found.')
        return

    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        imgs = sorted(p.glob('*.jpg'))
        print(f'{p.name}: {len(imgs)}')
        for sample in imgs[:5]:
            print('  -', sample.as_posix())

if __name__ == '__main__':
    main()
