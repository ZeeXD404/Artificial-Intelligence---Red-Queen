export interface MkbInvariants {
  xorInvolution: boolean;
  hammingSymmetry: boolean;
  hammingTriangle: boolean;
  permutationInverse: boolean;
  huffmanLossless: boolean;
  simdParity: boolean;
  bindingDemoRecovered: boolean;
}

export interface CapacityPoint {
  dim: number;
  k: number;
  naiveAcc: number;
  refinedAcc: number;
  theoreticalAcc: number;
  naiveAvgDist: number;
  refinedAvgDist: number;
}

export interface MkbConcept {
  id: string;
  lexicalId: string;
  lexicalEn: string;
  taxonomy: string[];
  attributes: string[];
  bitPreview: string;
  hexPrefix: string;
  popcount: number;
}

export interface OntologyPair {
  a: string;
  b: string;
  lexicalDist: number;
  semanticFull: number;
  taxDist: number;
  physDist: number;
  funcDist: number;
  causDist: number;
}

export interface MkbResult {
  engine: string;
  dim: number;
  seed: number;
  trials: number;
  vocabSize: number;
  cpuFeatures: {
    popcnt: boolean;
    avx2: boolean;
    avx512vpopcntdq: boolean;
  };
  invariants: MkbInvariants;
  compression: {
    sampleBytes: number;
    huffmanBytes: number;
    huffmanTotalBits: number;
    empiricalEntropyBpb: number;
    huffmanBpb: number;
    mkbBytesPerConcept: number;
    i8BytesPerConcept: number;
    f16BytesPerConcept: number;
    f32BytesPerConcept: number;
    ratioVsF32: number;
    ratioVsF16: number;
    ratioVsEmb384F32: number;
  };
  capacityCurve: CapacityPoint[];
  ontology: {
    subspaceBits: number;
    concepts: MkbConcept[];
    pairs: OntologyPair[];
    bindingDemo: {
      episodePreview: string;
      topObjectMatches: Array<{ label: string; dist: number }>;
      actionHuntDist: number;
      actionUnrelatedCodeDist: number;
    };
  };
  simdBench: {
    dbCount: number;
    dim: number;
    scalar: { nsPerPair: number; gbPerSec: number; checksum: number };
    popcnt: { nsPerPair: number; gbPerSec: number; speedupVsScalar: number; checksum: number };
    avx2: { nsPerPair: number; gbPerSec: number; speedupVsScalar: number; checksum: number };
  };
}

export interface CurvePoint {
  step: number;
  loss: number;
  acc: number;
}

export interface NeuralModelResult {
  arch: 'transformer' | 'deltanet' | 'hybrid' | 'hybrid_mkb';
  label: string;
  params: number;
  sizeF32Kb: number;
  sizeQ4Kb: number;
  gradCheckMaxRelErr: number;
  gradCheckPass: boolean;
  trainMs: number;
  tokensPerSec: number;
  finalTrainLoss: number;
  finalTrainAcc: number;
  idLoss: number;
  idAcc: number;
  oodLoss: number;
  oodAcc: number;
  mkbBitBalance?: number;
  generatedSample: string;
  curve: CurvePoint[];
}

export interface NeuralAblationResult {
  engine: string;
  task: 'mqar' | 'parity' | 'lm';
  steps: number;
  seed: number;
  dModel: number;
  initMode: 'naive' | 'refined';
  models: NeuralModelResult[];
}

export interface RefinementRow {
  finding: string;
  before: string;
  after: string;
  delta: string;
}

export interface LabBundle {
  mkb: MkbResult;
  ablations: {
    mqarNaive: NeuralAblationResult;
    mqarRefined: NeuralAblationResult;
    parityRefined: NeuralAblationResult;
    lmRefined: NeuralAblationResult;
  };
  refinementSummary: RefinementRow[];
}

/**
 * Pure binary algebra functions used by the interactive MKB Workbench
 * and covered by unit tests via `node:test`.
 */
export function xorBitStrings(a: string, b: string): string {
  const len = Math.min(a.length, b.length);
  let out = '';
  for (let i = 0; i < len; i++) {
    out += a[i] === b[i] ? '0' : '1';
  }
  return out;
}

export function hammingBitStrings(a: string, b: string): number {
  const len = Math.min(a.length, b.length);
  let dist = 0;
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) dist++;
  }
  return dist;
}

export function normalizedHamming(a: string, b: string): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  return hammingBitStrings(a, b) / len;
}

export function bundleBitStrings(items: string[], tieSeed = 42): string {
  if (items.length === 0) return '';
  const len = items[0].length;
  let state = tieSeed >>> 0;
  let out = '';
  for (let i = 0; i < len; i++) {
    let sum = 0;
    for (let j = 0; j < items.length; j++) {
      sum += items[j][i] === '1' ? 1 : -1;
    }
    if (sum > 0) {
      out += '1';
    } else if (sum < 0) {
      out += '0';
    } else {
      // Deterministic unbiased LCG tie-break
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      out += (state & 1) === 1 ? '1' : '0';
    }
  }
  return out;
}

export function deterministicRoleBits(roleName: string, length: number): string {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < roleName.length; i++) {
    h ^= roleName.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  let s = h || 1;
  let out = '';
  for (let i = 0; i < length; i++) {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    out += (s & 1) === 1 ? '1' : '0';
  }
  return out;
}

export function validateNumericBound(val: unknown, min: number, max: number, fallback: number): number {
  const n = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, Math.round(n)));
}
