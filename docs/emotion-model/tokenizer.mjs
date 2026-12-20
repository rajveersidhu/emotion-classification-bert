const punctuation = /[!-/:-@\[-`{-~\p{P}]/gu;
const chinese = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u{20000}-\u{2a6df}\u{2a700}-\u{2b73f}\u{2b740}-\u{2b81f}\u{2b820}-\u{2ceaf}\u{2f800}-\u{2fa1f}]/gu;

function basicTokens(text) {
  return text.replace(/[\t\n\r\p{Zs}]/gu, " ")
    .replace(/[\uFFFD\p{Cc}\p{Cf}]/gu, "")
    .replace(chinese, " $& ")
    .normalize("NFD")
    .replace(/\p{Mn}/gu, "")
    .toLowerCase()
    .replace(punctuation, " $& ")
    .split(/\s+/u)
    .filter(Boolean);
}

function wordpieces(token, ids) {
  const characters = Array.from(token);
  if (characters.length > 100) return [ids.get("[UNK]")];

  const pieces = [];
  for (let start = 0; start < characters.length;) {
    let end = characters.length;
    let id;
    while (end > start) {
      const piece = characters.slice(start, end).join("");
      id = ids.get(start === 0 ? piece : "##" + piece);
      if (id !== undefined) break;
      end--;
    }
    if (id === undefined) return [ids.get("[UNK]")];
    pieces.push(id);
    start = end;
  }
  return pieces;
}

export function encode(text, vocabulary, length) {
  const pieces = [];
  for (const segment of text.split(/(\[SEP\]|\[CLS\]|\[PAD\]|\[MASK\]|\[UNK\])/u)) {
    if (/^\[(SEP|CLS|PAD|MASK|UNK)\]$/u.test(segment)) {
      pieces.push(vocabulary.get(segment));
      continue;
    }
    for (const token of basicTokens(segment)) pieces.push(...wordpieces(token, vocabulary));
  }
  const ids = [vocabulary.get("[CLS]"), ...pieces.slice(0, length - 2), vocabulary.get("[SEP]")];
  const attention = new BigInt64Array(length).fill(1n, 0, ids.length);
  const input = new BigInt64Array(length).fill(BigInt(vocabulary.get("[PAD]")));
  input.set(ids.map(BigInt));
  return { input, attention, truncated: pieces.length > length - 2 };
}
