// Text rules between the models. No browser features here, so node can test it.

/** One usable line, or null. */
export function clean(text) {
  const s = text.split("\n").map((l) => l.trim()).filter(Boolean)[0]?.replace(/^["'“”‘’]+|["“”‘’]+$/g, "").trim();
  return s && s.length >= 4 && s.length <= 180 ? s : null;
}

/** "Your dog is lying on a couch, looking at the camera." -> "I'm lying on a couch, looking at you." or null */
export function firstPerson(seen) {
  const s = seen
    .replace(/^your dog(?:'s| is)\b/i, "I'm").replace(/^your dog has\b/i, "I have")
    .replace(/,? (?:possibly|perhaps|likely|probably)\b[^,.]*/g, "")
    .replace(/,? with (?:an? )?[\w ,]*?\bexpression\b/g, "")
    .replace(/,? (?:in|with) an? [\w -]*?\b(?:pose|posture|manner|setting|position)\b/g, "")
    .replace(/,? as if\b[^,.]*/g, "")
    // the mood model decides the mood, not the description
    .replace(/, (?:appearing|seeming|looking|feeling) (?:\w+ly )?(?:relaxed|comfortable|calm|content|happy|sad|angry|alert|curious|playful|excited|tired|sleepy|attentive)\b[^,.]*/g, "")
    .replace(/, appearing to be\b.*$/, "")
    .replace(/\b(in front of|next to|beside|behind|near|around) it\b/g, "$1 me")
    .replace(/\bits\b/g, "my").replace(/\bitself\b/g, "myself").replace(/\bthe camera\b/g, "you")
    .replace(/\s+([,.])/g, "$1").trim();
  return /^I('m| have)\b/.test(s) && !/\bdog\b/i.test(s) ? (/[.!?]$/.test(s) ? s : `${s}.`) : null;
}

/** Short sentences translate much better than ", looking at you" clauses. */
export function forDutch(s) {
  return s
    .replace(/, (?:and )?(?!(?:surrounded|during|including)\b)(?=\w+ing\b)/g, ". I'm ")
    .replace(/\bpanting with my tongue out\b/g, "panting. My tongue is out")
    .replace(/\bup at you\b/g, "at you").replace(/\blooking out(?=[.,]|$)/g, "looking outside").replace(/\brug\b/g, "carpet") // "rug" is Dutch for a back
    .split(/(?<=[.!?]) /);
}
export const fixDutch = (s) => s.replace(/(\w),?\s?'s (nachts|avonds|ochtends|middags|morgens)\b/g, "$1 's $2").replace(/\bIk blaff\b/g, "Ik blaf");
