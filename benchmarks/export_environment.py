"""Export an isolated reference environment's installed packages for reproduction."""
import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', required=True, help='Python executable in the reference environment')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    packages = subprocess.check_output([args.python, '-m', 'pip', 'freeze'], text=True)
    Path(args.output).write_text(packages, encoding='utf-8')
    print(f'Exported environment to {args.output}')


if __name__ == '__main__':
    main()
