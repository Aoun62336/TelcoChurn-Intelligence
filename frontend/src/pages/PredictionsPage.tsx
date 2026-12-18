import { useState, type ChangeEvent, type FormEvent } from 'react';
import {
  Button,
  Card,
  ErrorDisplay,
  LoadingIndicator,
} from '../components/common/UiComponents';
import {
  predictAndExplain,
  predictBatch,
  type BatchPredictionResponse,
  type CustomerRecord,
  type FeatureContribution,
  type PredictionExplanationResponse,
} from '../services/apiClient';

const INITIAL_FORM: CustomerRecord = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'No',
  Dependents: 'No',
  tenure: 12,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'Yes',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 85.0,
  TotalCharges: 1020.0,
};

const REQUIRED_FIELDS: Array<keyof CustomerRecord> = [
  'gender',
  'SeniorCitizen',
  'Partner',
  'Dependents',
  'tenure',
  'PhoneService',
  'MultipleLines',
  'InternetService',
  'OnlineSecurity',
  'OnlineBackup',
  'DeviceProtection',
  'TechSupport',
  'StreamingTV',
  'StreamingMovies',
  'Contract',
  'PaperlessBilling',
  'PaymentMethod',
  'MonthlyCharges',
  'TotalCharges',
];

const INTERNET_ADDONS: Array<
  | 'OnlineSecurity'
  | 'OnlineBackup'
  | 'DeviceProtection'
  | 'TechSupport'
  | 'StreamingTV'
  | 'StreamingMovies'
> = [
  'OnlineSecurity',
  'OnlineBackup',
  'DeviceProtection',
  'TechSupport',
  'StreamingTV',
  'StreamingMovies',
];

type NumericStrings = {
  tenure: string;
  MonthlyCharges: string;
  TotalCharges: string;
};

const INITIAL_NUMBERS: NumericStrings = {
  tenure: String(INITIAL_FORM.tenure),
  MonthlyCharges: String(INITIAL_FORM.MonthlyCharges),
  TotalCharges: String(INITIAL_FORM.TotalCharges),
};

const SAMPLE_BATCH_JSON = JSON.stringify(
  [
    INITIAL_FORM,
    {
      ...INITIAL_FORM,
      tenure: 60,
      Contract: 'Two year',
      InternetService: 'DSL',
      OnlineSecurity: 'Yes',
      TechSupport: 'Yes',
      PaperlessBilling: 'No',
      PaymentMethod: 'Bank transfer (automatic)',
      MonthlyCharges: 65.0,
      TotalCharges: 3900.0,
    },
  ],
  null,
  2
);

function parseCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

function parseBatchInput(raw: string): CustomerRecord[] {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error(
      'Provide a JSON array of customer records or upload a CSV file.'
    );
  }

  if (trimmed.startsWith('[')) {
    const parsed: unknown = JSON.parse(trimmed);
    if (!Array.isArray(parsed) || parsed.length === 0) {
      throw new Error(
        'Batch JSON must be a non-empty array of customer records.'
      );
    }
    return parsed as CustomerRecord[];
  }

  const lines = trimmed
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) {
    throw new Error(
      'CSV input must contain a header row and at least one data row.'
    );
  }

  const headers = parseCsvLine(lines[0]);
  const missingCols = REQUIRED_FIELDS.filter((col) => !headers.includes(col));
  if (missingCols.length > 0) {
    throw new Error(
      `CSV is missing required columns: ${missingCols.join(', ')}`
    );
  }

  return lines.slice(1).map((line) => {
    const values = parseCsvLine(line);
    const rowObj: Record<string, unknown> = {};
    headers.forEach((h, idx) => {
      if (!REQUIRED_FIELDS.includes(h as keyof CustomerRecord)) return;
      const val = values[idx] ?? '';
      if (h === 'SeniorCitizen' || h === 'tenure') {
        rowObj[h] = Number(val);
      } else if (h === 'MonthlyCharges') {
        rowObj[h] = Number(val);
      } else if (h === 'TotalCharges') {
        rowObj[h] = val === '' ? 0 : Number(val);
      } else {
        rowObj[h] = val;
      }
    });
    return rowObj as unknown as CustomerRecord;
  });
}

function formatFeatureName(raw: string): string {
  return raw
    .replace(/^num__/, '')
    .replace(/^cat__/, '')
    .replace(/_/g, ': ');
}

function DriverList({
  title,
  items,
  tone,
}: {
  title: string;
  items: FeatureContribution[];
  tone: 'increase' | 'decrease';
}) {
  const maxAbs = Math.max(...items.map((i) => Math.abs(i.contribution)), 0.01);
  return (
    <div className="rounded-lg border border-slate-200 p-4">
      <h3 className="text-sm font-semibold text-slate-800 mb-3">{title}</h3>
      {items.length === 0 ? (
        <p className="text-xs text-slate-500">
          No active contributors in this direction.
        </p>
      ) : (
        <div className="space-y-2.5">
          {items.map((item) => (
            <div key={item.feature}>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>{formatFeatureName(item.feature)}</span>
                <span>
                  {item.contribution > 0 ? '+' : ''}
                  {item.contribution.toFixed(4)}
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-slate-100">
                <div
                  className={`h-2 rounded-full ${
                    tone === 'increase' ? 'bg-rose-500' : 'bg-blue-600'
                  }`}
                  style={{
                    width: `${Math.min(
                      (Math.abs(item.contribution) / maxAbs) * 100,
                      100
                    )}%`,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function PredictionsPage() {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [form, setForm] = useState<CustomerRecord>(INITIAL_FORM);
  const [numInputs, setNumInputs] = useState<NumericStrings>(INITIAL_NUMBERS);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionExplanationResponse | null>(
    null
  );

  const [batchText, setBatchText] = useState<string>(SAMPLE_BATCH_JSON);
  const [batchSubmitting, setBatchSubmitting] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchResult, setBatchResult] =
    useState<BatchPredictionResponse | null>(null);

  const noPhone = form.PhoneService === 'No';
  const noInternet = form.InternetService === 'No';

  function handlePhoneServiceChange(next: 'Yes' | 'No') {
    setForm((prev) => ({
      ...prev,
      PhoneService: next,
      MultipleLines:
        next === 'No'
          ? 'No phone service'
          : prev.MultipleLines === 'No phone service'
            ? 'No'
            : prev.MultipleLines,
    }));
  }

  function handleInternetServiceChange(
    next: CustomerRecord['InternetService']
  ) {
    setForm((prev) => {
      const updated = { ...prev, InternetService: next };
      for (const addon of INTERNET_ADDONS) {
        updated[addon] =
          next === 'No'
            ? 'No internet service'
            : prev[addon] === 'No internet service'
              ? 'No'
              : prev[addon];
      }
      return updated;
    });
  }

  function handleReset() {
    setForm(INITIAL_FORM);
    setNumInputs(INITIAL_NUMBERS);
    setError(null);
    setResult(null);
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (submitting) return;

    const tenureVal = Number(numInputs.tenure);
    const monthlyVal = Number(numInputs.MonthlyCharges);
    const totalVal = Number(numInputs.TotalCharges);

    if (
      numInputs.tenure.trim() === '' ||
      numInputs.MonthlyCharges.trim() === '' ||
      numInputs.TotalCharges.trim() === '' ||
      !Number.isFinite(tenureVal) ||
      !Number.isFinite(monthlyVal) ||
      !Number.isFinite(totalVal) ||
      tenureVal < 0 ||
      monthlyVal < 0 ||
      totalVal < 0
    ) {
      setResult(null);
      setError(
        'Numeric fields (tenure, MonthlyCharges, TotalCharges) must be >= 0.'
      );
      return;
    }

    if (!Number.isInteger(tenureVal)) {
      setResult(null);
      setError('Tenure (months) must be a whole integer.');
      return;
    }

    const payload: CustomerRecord = {
      ...form,
      tenure: tenureVal,
      MonthlyCharges: monthlyVal,
      TotalCharges: totalVal,
    };

    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const res = await predictAndExplain(payload, 5);
      setResult(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Prediction request failed.'
      );
    } finally {
      setSubmitting(false);
    }
  }

  async function handleBatchFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setBatchText(text);
    setBatchError(null);
    setBatchResult(null);
  }

  async function handleBatchSubmit(e: FormEvent) {
    e.preventDefault();
    if (batchSubmitting) return;

    setBatchError(null);
    setBatchResult(null);

    let records: CustomerRecord[];
    try {
      records = parseBatchInput(batchText);
      if (records.length > 100) {
        throw new Error('Batch size exceeds maximum allowed (100 records).');
      }
    } catch (err) {
      setBatchError(
        err instanceof Error ? err.message : 'Invalid batch input.'
      );
      return;
    }

    setBatchSubmitting(true);
    try {
      const res = await predictBatch(records);
      setBatchResult(res);
    } catch (err) {
      setBatchError(
        err instanceof Error ? err.message : 'Batch prediction failed.'
      );
    } finally {
      setBatchSubmitting(false);
    }
  }

  const inputClass =
    'mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm disabled:bg-slate-100 disabled:text-slate-500';

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Customer Churn Prediction
          </h2>
          <p className="text-sm text-slate-500">
            Score a full 19-feature customer profile with logit explanations or
            run batch scoring (up to 100 records).
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1">
          <button
            type="button"
            onClick={() => setMode('single')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
              mode === 'single'
                ? 'bg-blue-600 text-white'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Single Customer
          </button>
          <button
            type="button"
            onClick={() => setMode('batch')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
              mode === 'batch'
                ? 'bg-blue-600 text-white'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Batch Scoring
          </button>
        </div>
      </div>

      {mode === 'single' ? (
        <>
          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-6">
            <Card title="1. Customer Demographics">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <label className="block text-xs font-medium text-slate-700">
                  Gender
                  <select
                    value={form.gender}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        gender: e.target.value as CustomerRecord['gender'],
                      })
                    }
                    className={inputClass}
                  >
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Senior Citizen
                  <select
                    value={form.SeniorCitizen}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        SeniorCitizen: Number(e.target.value) as 0 | 1,
                      })
                    }
                    className={inputClass}
                  >
                    <option value={0}>No (0)</option>
                    <option value={1}>Yes (1)</option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Partner
                  <select
                    value={form.Partner}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        Partner: e.target.value as 'Yes' | 'No',
                      })
                    }
                    className={inputClass}
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Dependents
                  <select
                    value={form.Dependents}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        Dependents: e.target.value as 'Yes' | 'No',
                      })
                    }
                    className={inputClass}
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </label>
              </div>
            </Card>

            <Card title="2. Services & Add-Ons">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <label className="block text-xs font-medium text-slate-700">
                  Phone Service
                  <select
                    value={form.PhoneService}
                    onChange={(e) =>
                      handlePhoneServiceChange(e.target.value as 'Yes' | 'No')
                    }
                    className={inputClass}
                  >
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Multiple Lines
                  <select
                    value={form.MultipleLines}
                    disabled={noPhone}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        MultipleLines: e.target
                          .value as CustomerRecord['MultipleLines'],
                      })
                    }
                    className={inputClass}
                  >
                    {noPhone ? (
                      <option value="No phone service">No phone service</option>
                    ) : (
                      <>
                        <option value="No">No</option>
                        <option value="Yes">Yes</option>
                      </>
                    )}
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Internet Service
                  <select
                    value={form.InternetService}
                    onChange={(e) =>
                      handleInternetServiceChange(
                        e.target.value as CustomerRecord['InternetService']
                      )
                    }
                    className={inputClass}
                  >
                    <option value="Fiber optic">Fiber optic</option>
                    <option value="DSL">DSL</option>
                    <option value="No">No</option>
                  </select>
                </label>

                {(
                  [
                    ['OnlineSecurity', 'Online Security'],
                    ['OnlineBackup', 'Online Backup'],
                    ['DeviceProtection', 'Device Protection'],
                    ['TechSupport', 'Tech Support'],
                    ['StreamingTV', 'Streaming TV'],
                    ['StreamingMovies', 'Streaming Movies'],
                  ] as const
                ).map(([field, label]) => (
                  <label
                    key={field}
                    className="block text-xs font-medium text-slate-700"
                  >
                    {label}
                    <select
                      value={form[field]}
                      disabled={noInternet}
                      onChange={(e) =>
                        setForm({
                          ...form,
                          [field]: e.target
                            .value as CustomerRecord['OnlineSecurity'],
                        })
                      }
                      className={inputClass}
                    >
                      {noInternet ? (
                        <option value="No internet service">
                          No internet service
                        </option>
                      ) : (
                        <>
                          <option value="No">No</option>
                          <option value="Yes">Yes</option>
                        </>
                      )}
                    </select>
                  </label>
                ))}
              </div>
            </Card>

            <Card title="3. Contract & Billing (All 19 Features Complete)">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <label className="block text-xs font-medium text-slate-700">
                  Tenure (months)
                  <input
                    type="number"
                    step={1}
                    value={numInputs.tenure}
                    onChange={(e) =>
                      setNumInputs({ ...numInputs, tenure: e.target.value })
                    }
                    className={inputClass}
                  />
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Contract
                  <select
                    value={form.Contract}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        Contract: e.target.value as CustomerRecord['Contract'],
                      })
                    }
                    className={inputClass}
                  >
                    <option value="Month-to-month">Month-to-month</option>
                    <option value="One year">One year</option>
                    <option value="Two year">Two year</option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Paperless Billing
                  <select
                    value={form.PaperlessBilling}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        PaperlessBilling: e.target.value as 'Yes' | 'No',
                      })
                    }
                    className={inputClass}
                  >
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Payment Method
                  <select
                    value={form.PaymentMethod}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        PaymentMethod: e.target
                          .value as CustomerRecord['PaymentMethod'],
                      })
                    }
                    className={inputClass}
                  >
                    <option value="Electronic check">Electronic check</option>
                    <option value="Mailed check">Mailed check</option>
                    <option value="Bank transfer (automatic)">
                      Bank transfer (automatic)
                    </option>
                    <option value="Credit card (automatic)">
                      Credit card (automatic)
                    </option>
                  </select>
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Monthly Charges ($)
                  <input
                    type="number"
                    step="0.01"
                    value={numInputs.MonthlyCharges}
                    onChange={(e) =>
                      setNumInputs({
                        ...numInputs,
                        MonthlyCharges: e.target.value,
                      })
                    }
                    className={inputClass}
                  />
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Total Charges ($)
                  <input
                    type="number"
                    step="0.01"
                    value={numInputs.TotalCharges}
                    onChange={(e) =>
                      setNumInputs({
                        ...numInputs,
                        TotalCharges: e.target.value,
                      })
                    }
                    className={inputClass}
                  />
                </label>
              </div>

              <div className="mt-6 flex flex-wrap items-center gap-3">
                <Button type="submit" disabled={submitting}>
                  {submitting ? 'Predicting...' : 'Predict Churn'}
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  onClick={handleReset}
                  disabled={submitting}
                >
                  Reset Defaults
                </Button>
                {submitting && <LoadingIndicator label="Running model..." />}
              </div>
            </Card>
          </form>

          {error && <ErrorDisplay message={error} />}

          {result && (
            <Card title="Prediction Result & Risk Drivers">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Predicted Class</p>
                  <p
                    className={`text-lg font-bold ${
                      result.prediction === 1
                        ? 'text-rose-600'
                        : 'text-emerald-600'
                    }`}
                  >
                    {result.prediction_label} ({result.prediction})
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Churn Probability</p>
                  <p className="text-lg font-bold text-slate-900">
                    {(result.churn_probability * 100).toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">
                    Non-Churn Probability
                  </p>
                  <p className="text-lg font-bold text-slate-900">
                    {((1 - result.churn_probability) * 100).toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Decision Threshold</p>
                  <p className="text-lg font-bold text-slate-900">
                    {result.decision_threshold.toFixed(2)}
                  </p>
                </div>
              </div>

              <div className="mt-5 grid gap-4 md:grid-cols-2">
                <DriverList
                  title="Top Churn-Increasing Contributors (Log-Odds)"
                  items={result.top_positive_contributors}
                  tone="increase"
                />
                <DriverList
                  title="Top Churn-Decreasing Contributors (Log-Odds)"
                  items={result.top_negative_contributors}
                  tone="decrease"
                />
              </div>

              <p className="mt-3 text-xs text-slate-500">
                Model: {result.model_name} v{result.model_version} (logit:{' '}
                {result.reconciled_logit.toFixed(4)}, intercept:{' '}
                {result.intercept.toFixed(4)}). Probability is a statistical
                estimate, not a guarantee of customer behavior.
              </p>
            </Card>
          )}
        </>
      ) : (
        <div className="space-y-6">
          <form
            onSubmit={(e) => void handleBatchSubmit(e)}
            className="space-y-4"
          >
            <Card title="Batch Customer Scoring (JSON Array or CSV, max 100 rows)">
              <div className="space-y-4">
                <label className="block text-xs font-medium text-slate-700">
                  Upload CSV or JSON file (optional)
                  <input
                    type="file"
                    accept=".csv,.json"
                    onChange={(e) => void handleBatchFileChange(e)}
                    className="mt-1 block text-xs text-slate-600"
                  />
                </label>

                <label className="block text-xs font-medium text-slate-700">
                  Batch Payload (JSON array or CSV text)
                  <textarea
                    rows={10}
                    value={batchText}
                    onChange={(e) => setBatchText(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-3 font-mono text-xs"
                  />
                </label>

                <div className="flex items-center gap-3">
                  <Button type="submit" disabled={batchSubmitting}>
                    {batchSubmitting
                      ? 'Scoring Batch...'
                      : 'Run Batch Prediction'}
                  </Button>
                  {batchSubmitting && (
                    <LoadingIndicator label="Scoring batch..." />
                  )}
                </div>
              </div>
            </Card>
          </form>

          {batchError && <ErrorDisplay message={batchError} />}

          {batchResult && (
            <Card title="Batch Prediction Results">
              <div className="grid gap-4 sm:grid-cols-3 mb-4">
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Total Scored</p>
                  <p className="text-lg font-bold text-slate-900">
                    {batchResult.successful_predictions} /{' '}
                    {batchResult.total_records}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Flagged Churn (1)</p>
                  <p className="text-lg font-bold text-rose-600">
                    {
                      batchResult.predictions.filter((p) => p.prediction === 1)
                        .length
                    }
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Retained (0)</p>
                  <p className="text-lg font-bold text-emerald-600">
                    {
                      batchResult.predictions.filter((p) => p.prediction === 0)
                        .length
                    }
                  </p>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead>
                    <tr className="text-left text-slate-500">
                      <th className="py-2 pr-4">Row</th>
                      <th className="py-2 pr-4">Prediction</th>
                      <th className="py-2 pr-4">Churn Probability</th>
                      <th className="py-2">Threshold</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {batchResult.predictions.map((p, idx) => (
                      <tr key={idx}>
                        <td className="py-2 pr-4 text-slate-600">#{idx + 1}</td>
                        <td
                          className={`py-2 pr-4 font-semibold ${
                            p.prediction === 1
                              ? 'text-rose-600'
                              : 'text-emerald-600'
                          }`}
                        >
                          {p.prediction_label} ({p.prediction})
                        </td>
                        <td className="py-2 pr-4 text-slate-900">
                          {(p.churn_probability * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 text-slate-600">
                          {p.decision_threshold.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
