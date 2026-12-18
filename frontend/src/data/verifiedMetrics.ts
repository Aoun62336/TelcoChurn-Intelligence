export const DATASET_DISTRIBUTION = {
  total: 7043,
  retained: { count: 5174, pct: 73.46 },
  churned: { count: 1869, pct: 26.54 },
};

export const V1_TEST_SET_METRICS = {
  source: 'Untouched Holdout Test Set (1,409 rows, Packaged v1.0.0 L1 @ 0.30)',
  rocAuc: 0.8426,
  prAuc: 0.6369,
  accuracy: 0.753,
  precision: 0.5241,
  recall: 0.7567,
  f1: 0.6193,
};

export const BASELINE_TEST_METRICS = {
  source: 'Baseline Holdout Test Set (1,409 rows, Balanced L2 @ 0.60)',
  rocAuc: 0.8415,
  prAuc: 0.6325,
  accuracy: 0.7622,
  precision: 0.5399,
  recall: 0.7059,
  f1: 0.6118,
};

export const VALIDATION_OOF_METRICS = {
  source: '5-Fold OOF Validation (5,634 train rows, Packaged v1.0.0 L1 @ 0.30)',
  rocAuc: 0.8452,
  prAuc: 0.6589,
  precision: 0.5422,
  recall: 0.7652,
  f1: 0.6347,
};

export const TOP_INCREASING_DRIVERS = [
  { feature: 'TotalCharges (standardized)', coef: 0.4679, oddsRatio: 1.5967 },
  { feature: 'InternetService: Fiber optic', coef: 0.3895, oddsRatio: 1.4763 },
  {
    feature: 'PaymentMethod: Electronic check',
    coef: 0.3178,
    oddsRatio: 1.3741,
  },
];

export const TOP_DECREASING_DRIVERS = [
  { feature: 'Contract: Two year', coef: -1.2977, oddsRatio: 0.2732 },
  { feature: 'tenure (standardized)', coef: -1.2016, oddsRatio: 0.3007 },
  { feature: 'Contract: One year', coef: -0.6618, oddsRatio: 0.5159 },
];

export const PERMUTATION_IMPORTANCE = [
  { feature: 'tenure', importance: 0.2577 },
  { feature: 'Contract', importance: 0.0554 },
  { feature: 'TotalCharges', importance: 0.0436 },
];
