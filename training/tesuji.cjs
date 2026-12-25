// Copyright (c) 2026 tokoroten
// SPDX-License-Identifier: MIT
"use strict";
// The techniques (tesuji) on the main line of a tsume-shogi puzzle, counted as the labels T1-T12 of the training data
// were.  JSON lines on stdin, {"id", "sfen", "line": [USI moves]}, and on stdout, {"id", "sfen", "f": {counts}}
// (or "error").  Built from TypeScript into this one file; it needs Node.js and nothing else.  MIT, as the repository.

// ---- input
var import_node_readline = require("readline");

// ---- the rules of shogi: positions and legal moves
var HAND_PIECES = ["P", "L", "N", "S", "G", "B", "R"];
var emptyHand = () => ({ P: 0, L: 0, N: 0, S: 0, G: 0, B: 0, R: 0 });
var other = (c) => c === "b" ? "w" : "b";
var base = (p) => p.type;
var clonePiece = (p) => p && { ...p };
var clonePosition = (p) => ({
  board: p.board.map(clonePiece),
  side: p.side,
  hands: { b: { ...p.hands.b }, w: { ...p.hands.w } }
});
function indexOf(s) {
  return s.rank * 9 + s.file;
}
function inBoard(s) {
  return s.file >= 0 && s.file < 9 && s.rank >= 0 && s.rank < 9;
}
function squareToUsi(s) {
  return `${9 - s.file}${String.fromCharCode(97 + s.rank)}`;
}
function squareFromUsi(text) {
  if (!/^[1-9][a-i]$/.test(text)) throw new Error(`Invalid USI square: ${text}`);
  return { file: 9 - Number(text[0]), rank: text.charCodeAt(1) - 97 };
}
function moveToUsi(move) {
  const tail = move.promote ? "+" : "";
  return move.drop ? `${move.piece}*${squareToUsi(move.to)}${tail}` : `${squareToUsi(move.from)}${squareToUsi(move.to)}${tail}`;
}
function moveFromUsi(text) {
  const m = /^([PLNSGBRK])\*([1-9][a-i])$/.exec(text);
  if (m) return { drop: true, piece: m[1], to: squareFromUsi(m[2]) };
  const n = /^([1-9][a-i])([1-9][a-i])(\+)?$/.exec(text);
  if (!n) throw new Error(`Invalid USI move: ${text}`);
  return { from: squareFromUsi(n[1]), to: squareFromUsi(n[2]), piece: "P", promote: !!n[3] };
}
var charPiece = (c) => ({ color: c === c.toUpperCase() ? "b" : "w", type: c.toUpperCase() });
function parseSfen(sfen) {
  var _a;
  const parts = sfen.trim().split(/\s+/);
  if (parts.length !== 4) throw new Error("SFEN must contain board, side, hands, and move number");
  if (!/^[1-9]\d*$/.test(parts[3])) throw new Error("SFEN move number must be a positive integer");
  const ranks = parts[0].split("/");
  if (ranks.length !== 9) throw new Error("SFEN board must contain nine ranks");
  const board = Array(81).fill(null);
  ranks.forEach((row, rank) => {
    let file = 0;
    for (let i = 0; i < row.length; i++) {
      let c = row[i];
      if (/^[1-9]$/.test(c)) {
        file += Number(c);
        continue;
      }
      const promoted = c === "+";
      if (promoted) c = row[++i];
      if (!/^[PLNSGBRKplnsgbrk]$/.test(c) || file >= 9) throw new Error(`Invalid SFEN board rank ${rank + 1}`);
      const piece = charPiece(c);
      piece.promoted = promoted;
      if (promoted && !"PLNSBR".includes(piece.type)) throw new Error("Only P/L/N/S/B/R may be promoted");
      board[rank * 9 + file++] = piece;
    }
    if (file !== 9) throw new Error(`SFEN rank ${rank + 1} has ${file} files`);
  });
  if (parts[1] !== "b" && parts[1] !== "w") throw new Error("SFEN side must be b or w");
  const hands = { b: emptyHand(), w: emptyHand() };
  if (parts[2] !== "-") {
    for (let i = 0; i < parts[2].length; ) {
      let digits = "";
      while (/\d/.test((_a = parts[2][i]) != null ? _a : "")) digits += parts[2][i++];
      const c = parts[2][i++];
      if (!/^[PLNSGBRplnsgbr]$/.test(c)) throw new Error("Invalid SFEN hand");
      const count = digits ? Number(digits) : 1;
      if (!Number.isSafeInteger(count) || count < 1) throw new Error("Invalid SFEN hand count");
      hands[c === c.toUpperCase() ? "b" : "w"][c.toUpperCase()] += count;
    }
  }
  return { board, side: parts[1], hands };
}
var dirs = (p) => {
  const f = p.color === "b" ? -1 : 1, gold = [[-1, f, false], [0, f, false], [1, f, false], [-1, 0, false], [1, 0, false], [0, -f, false]];
  if (p.promoted && "PLNS".includes(p.type)) return gold;
  if (p.promoted && p.type === "B") return [[-1, -1, true], [1, -1, true], [-1, 1, true], [1, 1, true], [-1, 0, false], [1, 0, false], [0, -1, false], [0, 1, false]];
  if (p.promoted && p.type === "R") return [[-1, 0, true], [1, 0, true], [0, -1, true], [0, 1, true], [-1, -1, false], [1, -1, false], [-1, 1, false], [1, 1, false]];
  switch (p.type) {
    case "P":
      return [[0, f, false]];
    case "L":
      return [[0, f, true]];
    case "N":
      return [[-1, 2 * f, false], [1, 2 * f, false]];
    case "S":
      return [[-1, f, false], [0, f, false], [1, f, false], [-1, -f, false], [1, -f, false]];
    case "G":
      return gold;
    case "B":
      return [[-1, -1, true], [1, -1, true], [-1, 1, true], [1, 1, true]];
    case "R":
      return [[-1, 0, true], [1, 0, true], [0, -1, true], [0, 1, true]];
    case "K":
      return [[-1, -1, false], [0, -1, false], [1, -1, false], [-1, 0, false], [1, 0, false], [-1, 1, false], [0, 1, false], [1, 1, false]];
  }
};
var promotionZone = (color, rank) => color === "b" ? rank <= 2 : rank >= 6;
var mustPromote = (type, color, rank) => type === "P" || type === "L" ? rank === (color === "b" ? 0 : 8) : type === "N" && (color === "b" ? rank <= 1 : rank >= 7);
var canPromote = (p, from, to) => !p.promoted && "PLNSBR".includes(p.type) && (promotionZone(p.color, from.rank) || promotionZone(p.color, to.rank));
function findKing(position, color) {
  const i = position.board.findIndex((p) => (p == null ? void 0 : p.color) === color && p.type === "K");
  return i < 0 ? void 0 : { file: i % 9, rank: Math.floor(i / 9) };
}
function isSquareAttacked(position, target, by) {
  for (let i = 0; i < 81; i++) {
    const p = position.board[i];
    if (!p || p.color !== by) continue;
    const from = { file: i % 9, rank: Math.floor(i / 9) };
    for (const [dx, dy, slide] of dirs(p)) for (let n = 1; ; n++) {
      const s = { file: from.file + dx * n, rank: from.rank + dy * n };
      if (!inBoard(s)) break;
      if (s.file === target.file && s.rank === target.rank) return true;
      if (position.board[indexOf(s)] || !slide) break;
    }
  }
  return false;
}
function isInCheck(position, color) {
  const king = findKing(position, color);
  return !!king && isSquareAttacked(position, king, other(color));
}
function pseudoMoves(position, color) {
  const moves = [];
  for (let i = 0; i < 81; i++) {
    const p = position.board[i];
    if (!p || p.color !== color) continue;
    const from = { file: i % 9, rank: Math.floor(i / 9) };
    for (const [dx, dy, slide] of dirs(p)) for (let n = 1; ; n++) {
      const to = { file: from.file + dx * n, rank: from.rank + dy * n };
      if (!inBoard(to)) break;
      const occupant = position.board[indexOf(to)];
      if ((occupant == null ? void 0 : occupant.color) === color) break;
      if ((occupant == null ? void 0 : occupant.type) !== "K") {
        if (!p.promoted && mustPromote(p.type, p.color, to.rank)) moves.push({ from, to, piece: p.type, promote: true });
        else {
          moves.push({ from, to, piece: p.type });
          if (canPromote(p, from, to)) moves.push({ from, to, piece: p.type, promote: true });
        }
      }
      if (occupant || !slide) break;
    }
  }
  for (const type of HAND_PIECES) if (position.hands[color][type] > 0) {
    for (let i = 0; i < 81; i++) if (!position.board[i]) {
      const to = { file: i % 9, rank: Math.floor(i / 9) };
      if (mustPromote(type, color, to.rank)) continue;
      if (type === "P") {
        let nifu = false;
        for (let r = 0; r < 9; r++) {
          const q = position.board[r * 9 + to.file];
          if ((q == null ? void 0 : q.color) === color && q.type === "P" && !q.promoted) nifu = true;
        }
        if (nifu) continue;
      }
      moves.push({ drop: true, piece: type, to });
    }
  }
  return moves;
}
function rawApply(position, move) {
  const p = clonePosition(position), color = p.side;
  if (!inBoard(move.to)) throw new Error("Move destination is off board");
  if (move.drop) {
    if (!HAND_PIECES.includes(move.piece) || p.hands[color][move.piece] < 1 || p.board[indexOf(move.to)]) throw new Error("Invalid drop");
    p.hands[color][move.piece]--;
    p.board[indexOf(move.to)] = { color, type: move.piece };
  } else {
    if (!move.from || !inBoard(move.from)) throw new Error("Move source is invalid");
    const piece = p.board[indexOf(move.from)];
    if (!piece || piece.color !== color) throw new Error("No moving piece");
    const captured = p.board[indexOf(move.to)];
    if ((captured == null ? void 0 : captured.color) === color || (captured == null ? void 0 : captured.type) === "K") throw new Error("Invalid capture");
    if (captured) p.hands[color][base(captured)]++;
    p.board[indexOf(move.from)] = null;
    p.board[indexOf(move.to)] = { ...piece, promoted: move.promote ? true : piece.promoted };
  }
  p.side = other(color);
  return p;
}
function generateLegalMoves(position, options = {}) {
  const color = position.side, enforcePawnDropMate = options.enforcePawnDropMate !== false;
  const result = [];
  for (const move of pseudoMoves(position, color)) {
    const next = rawApply(position, move);
    if (isInCheck(next, color)) continue;
    if (enforcePawnDropMate && move.drop && move.piece === "P" && isInCheck(next, other(color)) && generateLegalMoves(next, { enforcePawnDropMate: false }).length === 0) continue;
    result.push(move);
  }
  return result;
}
function applyMove(position, move) {
  const canonical = generateLegalMoves(position).find((m) => moveToUsi(m) === moveToUsi(move));
  if (!canonical) throw new Error(`Illegal move: ${moveToUsi(move)}`);
  return rawApply(position, canonical);
}

// ---- the techniques on a main line
var TESUJI_VERSION = "tesuji-5";
var PIECE_VALUE = { P: 1, L: 3, N: 4, S: 5, G: 6, B: 8, R: 10, K: 0 };
function dirs2(p) {
  const f = p.color === "b" ? -1 : 1;
  const gold = [[-1, f, false], [0, f, false], [1, f, false], [-1, 0, false], [1, 0, false], [0, -f, false]];
  if (p.promoted && "PLNS".includes(p.type)) return gold;
  if (p.promoted && p.type === "B") return [[-1, -1, true], [1, -1, true], [-1, 1, true], [1, 1, true], [-1, 0, false], [1, 0, false], [0, -1, false], [0, 1, false]];
  if (p.promoted && p.type === "R") return [[-1, 0, true], [1, 0, true], [0, -1, true], [0, 1, true], [-1, -1, false], [1, -1, false], [-1, 1, false], [1, 1, false]];
  switch (p.type) {
    case "P":
      return [[0, f, false]];
    case "L":
      return [[0, f, true]];
    case "N":
      return [[-1, 2 * f, false], [1, 2 * f, false]];
    case "S":
      return [[-1, f, false], [0, f, false], [1, f, false], [-1, -f, false], [1, -f, false]];
    case "G":
      return gold;
    case "B":
      return [[-1, -1, true], [1, -1, true], [-1, 1, true], [1, 1, true]];
    case "R":
      return [[-1, 0, true], [1, 0, true], [0, -1, true], [0, 1, true]];
    case "K":
      return [[-1, -1, false], [0, -1, false], [1, -1, false], [-1, 0, false], [1, 0, false], [-1, 1, false], [0, 1, false], [1, 1, false]];
  }
}
function attackersOf(position, target, color) {
  const out = [];
  const tf = target % 9, tr = Math.floor(target / 9);
  for (let i = 0; i < 81; i++) {
    const p = position.board[i];
    if (!p || p.color !== color) continue;
    const ff = i % 9, fr = Math.floor(i / 9);
    let hit = false;
    for (const [dx, dy, slide] of dirs2(p)) {
      for (let n = 1; ; n++) {
        const f = ff + dx * n, r = fr + dy * n;
        if (f < 0 || f > 8 || r < 0 || r > 8) break;
        if (f === tf && r === tr) {
          hit = true;
          break;
        }
        if (position.board[r * 9 + f] || !slide) break;
      }
      if (hit) break;
    }
    if (hit) out.push(i);
  }
  return out;
}
var DROP = /^([PLNSGBR])\*([1-9][a-i])$/;
var BOARD = /^([1-9][a-i])([1-9][a-i])(\+)?$/;
var other2 = (c) => c === "b" ? "w" : "b";
var zone = (c, rank) => c === "b" ? rank <= 2 : rank >= 6;
function play(position, usi) {
  const next = clonePosition(position);
  const color = next.side;
  const d = DROP.exec(usi);
  if (d) {
    const to2 = indexOf(squareFromUsi(d[2]));
    if (next.hands[color][d[1]] < 1 || next.board[to2]) throw new Error(`bad drop ${usi}`);
    next.hands[color][d[1]]--;
    const mover2 = { color, type: d[1] };
    next.board[to2] = mover2;
    next.side = other2(color);
    return { next, m: { to: to2, from: -1, drop: d[1], mover: mover2, captured: null, promote: false } };
  }
  const b = BOARD.exec(usi);
  if (!b) throw new Error(`bad usi ${usi}`);
  const from = indexOf(squareFromUsi(b[1])), to = indexOf(squareFromUsi(b[2]));
  const mover = next.board[from];
  if (!mover || mover.color !== color) throw new Error(`no mover for ${usi}`);
  const captured = next.board[to];
  if (captured && (captured.color === color || captured.type === "K")) throw new Error(`bad capture ${usi}`);
  if (captured) next.hands[color][captured.type]++;
  next.board[from] = null;
  next.board[to] = { ...mover, promoted: b[3] === "+" ? true : mover.promoted };
  next.side = other2(color);
  return { next, m: { to, from, mover: { ...mover }, captured: captured ? { ...captured } : null, promote: b[3] === "+" } };
}
function lineAligned(piece, color, from, king) {
  const ff = from % 9, fr = Math.floor(from / 9), kf = king % 9, kr = Math.floor(king / 9);
  const dx = kf - ff, dy = kr - fr;
  const fwd = color === "b" ? -1 : 1;
  if (piece === "L") return dx === 0 && Math.sign(dy) === fwd ? Math.abs(dy) : 0;
  if (piece === "R") return dx === 0 || dy === 0 ? Math.max(Math.abs(dx), Math.abs(dy)) : 0;
  if (piece === "B") return Math.abs(dx) === Math.abs(dy) ? Math.abs(dx) : 0;
  return 0;
}
var isSlider = (p) => p.type === "L" || p.type === "B" || p.type === "R";
function between(a, b) {
  const af = a % 9, ar = Math.floor(a / 9), bf = b % 9, br = Math.floor(b / 9);
  const dx = Math.sign(bf - af), dy = Math.sign(br - ar);
  if (!(af === bf || ar === br || Math.abs(bf - af) === Math.abs(br - ar))) return [];
  const out = [];
  for (let f = af + dx, r = ar + dy; f !== bf || r !== br; f += dx, r += dy) out.push(r * 9 + f);
  return out;
}
function legalWithHand(position, keep) {
  const p = clonePosition(position);
  const hand = p.hands[p.side];
  for (const k of Object.keys(hand)) hand[k] = k === keep ? 1 : 0;
  return generateLegalMoves(p).map(moveToUsi);
}
function matedUpToF(pos, attacker, defender) {
  if (pos.side !== defender || !isInCheck(pos, defender)) return false;
  const kingNow = indexOf(findKing(pos, defender));
  const lines = attackersOf(pos, kingNow, attacker).flatMap((c) => between(c, kingNow));
  const escapes = generateLegalMoves(Object.assign(clonePosition(pos), {
    hands: { ...pos.hands, [defender]: Object.fromEntries(Object.keys(pos.hands[defender]).map((k) => [k, 0])) }
  })).filter((mv) => {
    var _a;
    if (!mv.to) return true;
    const to = indexOf(mv.to);
    if (!lines.includes(to)) return true;
    return mv.from !== void 0 && ((_a = pos.board[indexOf(mv.from)]) == null ? void 0 : _a.type) === "K";
  });
  return escapes.length === 0;
}
var destination = (usi) => indexOf(squareFromUsi(usi.replace("+", "").slice(-2)));
var cheb = (a, b) => Math.max(Math.abs(a % 9 - b % 9), Math.abs(Math.floor(a / 9) - Math.floor(b / 9)));
function lineTesuji(sfen, line, validate = false) {
  var _a;
  let pos = parseSfen(sfen);
  const attacker = pos.side, defender = other2(attacker);
  const f = {
    plies: line.length,
    sac: 0,
    freeSac: 0,
    hanging: 0,
    hangingCaptured: 0,
    focal: 0,
    sacByKing: 0,
    nonPromo: 0,
    nonPromoBR: 0,
    longDrop: 0,
    discovered: 0,
    unsupported: 0,
    nonPromoDef: 0,
    nonPromoFinal: 0,
    interpose: 0,
    chuai: 0,
    firstSac: false,
    firstFreeSac: false,
    firstHanging: false,
    firstDropCheck: false,
    given: 0,
    taken: 0,
    net: 0,
    kingMoves: 0,
    kingDisp: 0,
    kingMaxDisp: 0,
    kingRankDelta: 0,
    kingDrag: false,
    narabe: false,
    attackerCapture: 0,
    capturedDrop: 0,
    finalCapturedDrop: false,
    defCapturedInterpose: 0,
    sacPlies: [],
    nonPromoUfz: 0,
    nonPromoUfzGap: null,
    nonPromoUfzPoints: []
  };
  const hand0 = { b: { ...pos.hands.b }, w: { ...pos.hands.w } };
  const k0 = findKing(pos, defender);
  if (!k0) throw new Error("no defender king");
  const king0 = indexOf(k0);
  let king = king0;
  const toward = (sq) => {
    const dr = Math.floor(sq / 9) - Math.floor(king0 / 9);
    return attacker === "b" ? dr : -dr;
  };
  const parsed = [];
  for (let i = 0; i < line.length; i++) {
    const usi = line[i];
    const before = pos;
    const { next, m } = play(pos, usi);
    if (validate) {
      if (!legalWithHand(before, m.drop).includes(usi)) throw new Error(`illegal move at ply ${i}`);
      if (before.side === attacker && !isInCheck(next, defender)) throw new Error(`attacker move ${i} is not a check`);
    }
    parsed.push(m);
    if (before.side === attacker) {
      if (m.captured) {
        f.taken += PIECE_VALUE[m.captured.type];
        f.attackerCapture++;
      }
      const capturedDrop = m.drop !== void 0 && before.hands[attacker][m.drop] > hand0[attacker][m.drop];
      if (capturedDrop) f.capturedDrop++;
      f.finalCapturedDrop = capturedDrop;
      const defAtt = attackersOf(next, m.to, defender);
      const support = attackersOf(next, m.to, attacker).filter((s) => s !== m.to);
      const hanging = defAtt.length >= 1 && support.length === 0;
      if (support.length === 0) f.unsupported++;
      const reply = line[i + 1];
      let sac = false;
      if (reply !== void 0 && !DROP.test(reply)) {
        const rb = BOARD.exec(reply);
        if (rb && indexOf(squareFromUsi(rb[2])) === m.to) sac = true;
      }
      let freeSac = false;
      if (sac) {
        const after = line[i + 2];
        freeSac = !(after !== void 0 && destination(after) === m.to);
        f.sac++;
        f.sacPlies.push(i);
        if (freeSac) f.freeSac++;
        if (defAtt.length >= 2) f.focal++;
        const rb = BOARD.exec(reply);
        if (((_a = next.board[indexOf(squareFromUsi(rb[1]))]) == null ? void 0 : _a.type) === "K") f.sacByKing++;
      }
      if (hanging) {
        f.hanging++;
        if (sac) f.hangingCaptured++;
      }
      if (m.drop === void 0 && !m.promote && !m.mover.promoted && "PLNSBR".includes(m.mover.type) && (zone(attacker, Math.floor(m.from / 9)) || zone(attacker, Math.floor(m.to / 9)))) {
        f.nonPromo++;
        if (m.mover.type === "B" || m.mover.type === "R") f.nonPromoBR++;
        if (i === line.length - 1) f.nonPromoFinal++;
      }
      if (m.drop !== void 0 && lineAligned(m.drop, attacker, m.to, king) >= 3) f.longDrop++;
      const checkers = attackersOf(next, king, attacker);
      if (checkers.some((s) => s !== m.to)) f.discovered++;
      if (i === 0) {
        f.firstSac = sac;
        f.firstFreeSac = freeSac;
        f.firstHanging = hanging;
        f.firstDropCheck = m.drop !== void 0;
      }
    } else {
      if (m.captured) f.given += PIECE_VALUE[m.captured.type];
      if (m.drop === void 0 && !m.promote && !m.mover.promoted && "PLNSBR".includes(m.mover.type) && (zone(defender, Math.floor(m.from / 9)) || zone(defender, Math.floor(m.to / 9)))) f.nonPromoDef++;
      if (m.mover.type === "K") {
        f.kingMoves++;
        king = m.to;
        const d = cheb(king0, king);
        if (d > f.kingMaxDisp) f.kingMaxDisp = d;
        if (m.captured && (d >= 2 || toward(king) >= 1)) f.kingDrag = true;
      } else if (!m.captured) {
        const checkers = attackersOf(before, king, attacker).filter((s) => isSlider(before.board[s]));
        if (checkers.some((c) => between(c, king).includes(m.to))) {
          f.interpose++;
          if (cheb(m.to, king) >= 2) f.chuai++;
          if (m.drop !== void 0 && before.hands[defender][m.drop] > hand0[defender][m.drop]) {
            f.defCapturedInterpose++;
          }
        }
      }
    }
    pos = next;
  }
  if (validate && !matedUpToF(pos, attacker, defender)) throw new Error("line does not end in mate");
  f.net = f.given - f.taken;
  f.kingDisp = cheb(king0, king);
  f.kingRankDelta = toward(king);
  f.narabe = line.length >= 5 && f.sac === 0 && f.unsupported === 0;
  f.nonPromoUfzPoints = lineNonPromoUfz(sfen, line);
  f.nonPromoUfz = f.nonPromoUfzPoints.length;
  for (const p of f.nonPromoUfzPoints) {
    const gap = line.length - p.pawnDropPly;
    if (f.nonPromoUfzGap === null || gap > f.nonPromoUfzGap) f.nonPromoUfzGap = gap;
  }
  return f;
}
function usiSet(pos, enforcePawnDropMate) {
  return generateLegalMoves(pos, enforcePawnDropMate ? void 0 : { enforcePawnDropMate: false }).map(moveToUsi);
}
function lineNonPromoUfz(sfen, line) {
  const out = [];
  let lastDrop = -1;
  for (let j = 2; j < line.length; j += 2) if (line[j].startsWith("P*")) lastDrop = j;
  if (lastDrop < 0) return out;
  let pos = parseSfen(sfen);
  for (let i = 0; i < lastDrop; i++) {
    const mv = line[i];
    const promo = mv + "+";
    if (i % 2 === 0 && !mv.includes("*") && !mv.endsWith("+") && usiSet(pos, true).includes(promo)) {
      let q = applyMove(pos, moveFromUsi(promo));
      for (let j = i + 1; j < line.length; j++) {
        const lg = usiSet(q, true);
        if (j % 2 === 0 && line[j].startsWith("P*")) {
          if (!lg.includes(line[j])) {
            if (usiSet(q, false).includes(line[j])) {
              out.push({ nonPromoPly: i + 1, move: mv, pawnDropPly: j + 1, drop: line[j] });
            }
            break;
          }
        }
        if (!lg.includes(line[j])) break;
        q = applyMove(q, moveFromUsi(line[j]));
      }
    }
    pos = applyMove(pos, moveFromUsi(mv));
  }
  return out;
}

// ---- JSON lines
async function main() {
  const rl = (0, import_node_readline.createInterface)({ input: process.stdin, crlfDelay: Infinity });
  const out = [];
  const flush = () => {
    if (out.length) {
      process.stdout.write(out.join(""));
      out.length = 0;
    }
  };
  for await (const text of rl) {
    if (!text) continue;
    const row = JSON.parse(text);
    const line = Array.isArray(row.line) ? row.line : String(row.line).trim().split(/\s+/).filter(Boolean);
    delete row.line;
    try {
      row.f = lineTesuji(row.sfen, line, true);
    } catch (e) {
      row.error = String(e && e.message || e);
    }
    row.v = TESUJI_VERSION;
    out.push(JSON.stringify(row) + "\n");
    if (out.length >= 1e3) flush();
  }
  flush();
}
main().catch((e) => {
  console.error(e);
  process.exit(1);
});
