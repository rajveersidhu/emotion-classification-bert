const chineseCharacters = /[\u{4E00}-\u{9FFF}\u{3400}-\u{4DBF}\u{20000}-\u{2A6DF}\u{2A700}-\u{2B73F}\u{2B740}-\u{2B81F}\u{2B820}-\u{2CEAF}\u{F900}-\u{FAFF}\u{2F800}-\u{2FA1F}]/gu;
const punctuation = /([\u0021-\u002F\u003A-\u0040\u005B-\u0060\u007B-\u007E\p{P}])/gu;
const controls = /[\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}\uFFFD]/gu;

export function encode(text, vocabulary, length = 64) {
  const id = token => vocabulary.get(token);
  const normalized = text.replace(/[\t\n\r]/g, " ").replace(controls, "")
    .replace(chineseCharacters, " $& ").toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "")
    .replace(punctuation, " $1 ");
  const tokens = [];
  for (const word of normalized.trim().split(/\s+/u).filter(Boolean)) {
    const points = Array.from(word);
    if (points.length > 100) {
      tokens.push(id("[UNK]"));
      continue;
    }
    const pieces = [];
    let start = 0;
    while (start < points.length) {
      let end = points.length;
      for (; end > start; end -= 1) {
        const piece = (start ? "##" : "") + points.slice(start, end).join("");
        if (vocabulary.has(piece)) {
          pieces.push(id(piece));
          break;
        }
      }
      if (end === start) break;
      start = end;
    }
    tokens.push(...(start === points.length ? pieces : [id("[UNK]")]));
  }
  const input = [id("[CLS]"), ...tokens.slice(0, length - 2), id("[SEP]")];
  const attention = new BigInt64Array(length);
  attention.fill(1n, 0, input.length);
  const ids = new BigInt64Array(length);
  ids.fill(BigInt(id("[PAD]")));
  ids.set(input.map(BigInt));
  return { ids, attention, truncated: tokens.length > length - 2 };
}
