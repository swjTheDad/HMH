"""The repository stays blind to the test videos: no video is named in its docs, code or tests, so no answer tied to one
reaches the agent that later works on that video. Each video's agent records what it finds under its own trajectory in
/data (AGENTS.md); the repository holds only what holds for any video."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r'\b(?:dorm|video|clip)\d{2,4}\b'      # numbered videos, and neutral clip names (a word and
                  r'|\b[a-z]{3,9}0\d\b')                 # its number: the name an agent sees for its clip)
ALLOWED = {'tests/workflow/test_batch.py'}          # the batch tool's own naming of numbered videos
TEXT = ('.md', '.txt', '.py', '.json', '.yaml', '.toml')


def test_no_test_video_is_named_in_the_repository():
    files = [ROOT / 'AGENTS.md', *ROOT.glob('docs/**/*'), *ROOT.glob('obj_retarget/**/*'), *ROOT.glob('tests/**/*.py'),
             *ROOT.glob('configs/*')]
    found = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if not p.is_file() or rel in ALLOWED or p.suffix not in TEXT or '__pycache__' in rel:
            continue
        found += [f'{rel}:{i}: {line.strip()[:100]}' for i, line in enumerate(p.read_text(errors='ignore').splitlines(), 1)
                  if NAME.search(line)]
    assert not found, 'a test video is named in the repository (write the general rule instead):\n' + '\n'.join(found[:20])


SOURCE = re.compile(r'\b\d+(?:/\d+)*\.mp4\b')   # a numbered source file cited as evidence ("3.mp4 f40-52", "1/3.mp4")


def test_no_numbered_source_video_is_cited_in_docs_or_code():
    """Docs and code cite what held on a development clip without naming it or its frames: a numbered file is how the
    development videos were named, and its frame numbers are an answer. Tests may still use such names for the files
    they make."""
    files = [ROOT / 'AGENTS.md', *ROOT.glob('docs/**/*'), *ROOT.glob('obj_retarget/**/*'), *ROOT.glob('configs/*')]
    found = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if not p.is_file() or p.suffix not in TEXT or '__pycache__' in rel:
            continue
        found += [f'{rel}:{i}: {line.strip()[:100]}' for i, line in enumerate(p.read_text(errors='ignore').splitlines(), 1)
                  if SOURCE.search(line)]
    assert not found, 'a development video is cited by its file name (say what held, not where):\n' + '\n'.join(found[:20])


FRAMES = re.compile(r'(?<![\w.\'"/{])f(?!(?:16|32|64)(?![\d-]))\d{2,4}(?:-\d{1,4})?\b'   # a frame cited as evidence: f96,
                    r'|(?<![\w.\'"/{])f\d-\d{1,4}\b|\(f\d{1,4}\)')   # f64-74, f0-78, (f8); not the dtypes f16, f32, f64
EXAMPLE = re.compile(r'"why"')                    # a documented record's own example text may cite its frames


def prose(path):
    """(line number, text) of what a file says in words: the comments and docstrings of a Python file (its code is not
    prose: f32 is a dtype, f0 a variable), every line of a document."""
    import io
    import tokenize
    text = path.read_text(errors='ignore')
    if path.suffix != '.py':
        return list(enumerate(text.splitlines(), 1))
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.string))
            elif tok.type == tokenize.STRING and tok.string.lstrip('rRbBuU')[:3] in ('"""', "'''"):
                out += [(tok.start[0] + k, line) for k, line in enumerate(tok.string.splitlines())]
    except (tokenize.TokenError, SyntaxError):
        pass
    return out


def cited_frames(files):
    found = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
        if not p.is_file() or p.suffix not in TEXT or '__pycache__' in rel:
            continue
        found += [f'{rel}:{i}: {line.strip()[:100]}' for i, line in prose(p)
                  if FRAMES.search(line) and not EXAMPLE.search(line)]
    return found


def test_no_frame_of_a_development_video_is_cited_in_docs_or_comments():
    """What held on a development clip is written as the rule it taught, not as where it happened: "f96-110" is a frame
    of one video, and what the object did there is that video's answer. The agent that later works on the video must
    not find it in the repository."""
    found = cited_frames([ROOT / 'AGENTS.md', *ROOT.glob('docs/**/*'), *ROOT.glob('obj_retarget/**/*.py'), *ROOT.glob('configs/*')])
    assert not found, 'a frame of a development video is cited (say what holds for any video):\n' + '\n'.join(found[:20])


def test_the_frame_check_reads_prose_and_leaves_code_alone(tmp_path):
    leak = tmp_path / 'leak.py'
    leak.write_text('"""A box turned the wrong way from f96 and back over f64-74."""\n'
                    '# its print showed only from (f8)\nvalue = 1\n')
    assert len(cited_frames([leak])) == 2
    code = tmp_path / 'code.py'
    code.write_text('"""Depth as f32, a path like runs/f12, a format {f12}."""\n'
                    'f12 = 3; f64 = float; name = f"{f12}"; d = dict(f96=1)   # f(x) and frames 3-5 are fine here\n')
    assert not cited_frames([code])
    doc = tmp_path / 'doc.md'
    doc.write_text('{"why": "f40-52 the hand wraps the pole; hidden f60-80"}\nThe solve jumped at f68.\n')
    assert len(cited_frames([doc])) == 1                                  # the example record may, the statement may not
