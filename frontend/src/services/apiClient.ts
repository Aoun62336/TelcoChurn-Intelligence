export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

const API_KEY = import.meta.env.VITE_API_KEY as string | undefined;

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export interface HealthResponse {
  status: 'healthy' | 'degraded';
  model_loaded: boolean;
  api_version: string;
  model_name?: string | null;
  model_version?: string | null;
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<T> {
  const { timeoutMs = 8000, signal: externalSignal, ...fetchOptions } = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...fetchOptions,
      headers: {
        'Content-Type': 'application/json',
        ...(API_KEY ? { 'X-API-Key': API_KEY } : {}),
        ...fetchOptions.headers,
      },
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const body = (await response.json()) as { detail?: string };
        if (body.detail) detail = body.detail;
      } catch {
        // ignore JSON parse error on error body
      }
      throw new ApiError(detail, response.status);
    }

    return (await response.json()) as T;
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener('abort', onExternalAbort);
  }
}

export function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiRequest<HealthResponse>('/health', { signal });
}

export interface ModelInfoResponse {
  model_name: string;
  model_version: string;
  algorithm: string;
  hyperparameters: Record<string, unknown>;
  decision_threshold: number;
  expected_feature_count: number;
  input_schema: Record<string, unknown>;
}

export function fetchModelInfo(
  signal?: AbortSignal
): Promise<ModelInfoResponse> {
  return apiRequest<ModelInfoResponse>('/api/v1/model/info', { signal });
}

export interface CustomerRecord {
  gender: 'Female' | 'Male';
  SeniorCitizen: 0 | 1;
  Partner: 'No' | 'Yes';
  Dependents: 'No' | 'Yes';
  tenure: number;
  PhoneService: 'No' | 'Yes';
  MultipleLines: 'No' | 'No phone service' | 'Yes';
  InternetService: 'DSL' | 'Fiber optic' | 'No';
  OnlineSecurity: 'No' | 'No internet service' | 'Yes';
  OnlineBackup: 'No' | 'No internet service' | 'Yes';
  DeviceProtection: 'No' | 'No internet service' | 'Yes';
  TechSupport: 'No' | 'No internet service' | 'Yes';
  StreamingTV: 'No' | 'No internet service' | 'Yes';
  StreamingMovies: 'No' | 'No internet service' | 'Yes';
  Contract: 'Month-to-month' | 'One year' | 'Two year';
  PaperlessBilling: 'No' | 'Yes';
  PaymentMethod:
    | 'Bank transfer (automatic)'
    | 'Credit card (automatic)'
    | 'Electronic check'
    | 'Mailed check';
  MonthlyCharges: number;
  TotalCharges: number;
}

export interface PredictionResponse {
  prediction: 0 | 1;
  prediction_label: 'No Churn' | 'Churn';
  churn_probability: number;
  decision_threshold: number;
  model_name: string;
  model_version: string;
}

export interface FeatureContribution {
  feature: string;
  transformed_value: number;
  coefficient: number;
  contribution: number;
}

export interface PredictionExplanationResponse extends PredictionResponse {
  intercept: number;
  reconciled_logit: number;
  top_positive_contributors: FeatureContribution[];
  top_negative_contributors: FeatureContribution[];
}

export interface BatchPredictionResponse {
  total_records: number;
  successful_predictions: number;
  predictions: PredictionResponse[];
  model_name: string;
  model_version: string;
  decision_threshold: number;
}

export function predictSingle(
  record: CustomerRecord
): Promise<PredictionResponse> {
  return apiRequest<PredictionResponse>('/api/v1/predict', {
    method: 'POST',
    body: JSON.stringify(record),
  });
}

export function predictAndExplain(
  record: CustomerRecord,
  topK = 5
): Promise<PredictionExplanationResponse> {
  return apiRequest<PredictionExplanationResponse>(
    `/api/v1/predict/explain?top_k=${topK}`,
    {
      method: 'POST',
      body: JSON.stringify(record),
    }
  );
}

export function predictBatch(
  records: CustomerRecord[]
): Promise<BatchPredictionResponse> {
  return apiRequest<BatchPredictionResponse>('/api/v1/predict/batch', {
    method: 'POST',
    body: JSON.stringify({ records }),
  });
}
