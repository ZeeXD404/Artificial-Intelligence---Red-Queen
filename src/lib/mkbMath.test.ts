import test from 'node:test';
import assert from 'node:assert/strict';
import {
  xorBitStrings,
  hammingBitStrings,
  normalizedHamming,
  bundleBitStrings,
  deterministicRoleBits,
  validateNumericBound,
} from './mkbMath';

test('XOR binding is an exact involution: (a ^ b) ^ b === a', () => {
  const a = '10110010111100001010101001010101';
  const b = '01101100101010101100110000111100';
  const bound = xorBitStrings(a, b);
  assert.equal(xorBitStrings(bound, b), a);
  assert.equal(xorBitStrings(bound, a), b);
});

test('Hamming distance satisfies identity, symmetry, and triangle inequality', () => {
  const a = deterministicRoleBits('OBJEK', 128);
  const b = deterministicRoleBits('AKSI', 128);
  const c = deterministicRoleBits('LOKASI', 128);
  assert.equal(hammingBitStrings(a, a), 0);
  assert.equal(hammingBitStrings(a, b), hammingBitStrings(b, a));
  assert.ok(hammingBitStrings(a, c) <= hammingBitStrings(a, b) + hammingBitStrings(b, c));
  assert.equal(normalizedHamming(a, a), 0);
});

test('Bundled role-filler memory recovers original concepts closest via Hamming unbind', () => {
  const roleObj = deterministicRoleBits('ROLE_OBJ', 128);
  const roleAct = deterministicRoleBits('ROLE_ACT', 128);
  const fCat = deterministicRoleBits('CONCEPT_CAT', 128);
  const fDog = deterministicRoleBits('CONCEPT_DOG', 128);
  const fHunt = deterministicRoleBits('CONCEPT_HUNT', 128);

  const episode = bundleBitStrings(
    [xorBitStrings(roleObj, fCat), xorBitStrings(roleAct, fHunt)],
    77
  );
  const recovered = xorBitStrings(episode, roleObj);
  assert.ok(normalizedHamming(recovered, fCat) < normalizedHamming(recovered, fDog));
  assert.ok(normalizedHamming(recovered, fCat) < 0.35);
});

test('validateNumericBound clamps inputs safely and rejects non-finite values', () => {
  assert.equal(validateNumericBound(100, 256, 8192, 2048), 256);
  assert.equal(validateNumericBound(99999, 256, 8192, 2048), 8192);
  assert.equal(validateNumericBound(NaN, 256, 8192, 2048), 2048);
  assert.equal(validateNumericBound('1024', 256, 8192, 2048), 1024);
});
