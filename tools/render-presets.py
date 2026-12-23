# SPDX-License-Identifier: MIT
"""Render only portable path tokens. Does not load models or generate SSD policy."""
import argparse
from pathlib import Path

def render(text, models, projectors, templates):
    for token,value in [('MODEL_ROOT',models),('PROJECTOR_ROOT',projectors),('TEMPLATE_ROOT',templates)]:
        if not value or any(c in value for c in '\r\n\0'):
            raise ValueError('A root is empty or contains an invalid control character')
        text=text.replace('@'+token+'@',value.replace('\\','/').rstrip('/'))
    if any('@'+x+'@' in text for x in ['MODEL_ROOT','PROJECTOR_ROOT','TEMPLATE_ROOT']):
        raise ValueError('Unresolved path token')
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True);p.add_argument('--projectors',required=True);p.add_argument('--templates',required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    text=render(a.input.read_text(encoding='utf-8-sig'),a.models,a.projectors,a.templates)
    if a.output.resolve()==a.input.resolve():raise ValueError('Use a separate output file')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(text,encoding='utf-8')

if __name__=='__main__':main()
