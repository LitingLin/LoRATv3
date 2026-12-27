import re

def atof(text):
    try:
        retval = float(text)
    except ValueError:
        retval = text
    return retval

# Windows File Explorer's order of the printable ASCII characters, case ignored: these symbols, then numbers, then
# letters; ' and - are skipped and only break ties (none, then ', then -)
_SYMBOLS = ' !"#$%&()*,./:;?@[\\]^_`{|}~+<=>'
_NUMBER = len(_SYMBOLS)
_RANKS = {c: i for i, c in enumerate(_SYMBOLS)}
_RANKS.update((c, _NUMBER + 1 + i) for i, c in enumerate('abcdefghijklmnopqrstuvwxyz'))
_OTHER = _NUMBER + 27
_SKIPPED = {"'": 0, '-': 1}

def natural_keys(text):
    '''
    alist.sort(key=natural_keys) sorts in human order: as Windows File Explorer (StrCmpLogicalW) sorts names of
    printable ASCII characters (2.jpg before 10.jpg, frame (2).jpg before frame.jpg); digits of other scripts are
    numbers too, other characters come after the ASCII letters, by code point
    http://nedbatchelder.com/blog/200712/human_sorting.html
    '''
    units, skipped = [], []
    for token in re.findall(r'\d{1,19}|\D', text.lower()):
        if token.isdecimal():  # by value; of equal values, the one with more leading zeros first
            units.append((_NUMBER, int(token), -len(token)))
        elif token in _SKIPPED:  # of names equal otherwise, the one with it further right first
            skipped.append((-len(units), _SKIPPED[token]))
        else:
            units.append((_RANKS.get(token, _OTHER), ord(token)))
    return units, skipped, text
