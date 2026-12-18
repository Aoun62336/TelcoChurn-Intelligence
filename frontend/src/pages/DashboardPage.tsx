import { Activity, AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  Button,
  Card,
  ErrorDisplay,
  LoadingIndicator,
} from '../components/common/UiComponents';
import {
  BASELINE_TEST_METRICS,
  DATASET_DISTRIBUTION,
  PERMUTATION_IMPORTANCE,
  TOP_DECREASING_DRIVERS,
  TOP_INCREASING_DRIVERS,
  V1_TEST_SET_METRICS,
  VALIDATION_OOF_METRICS,
} from '../data/verifiedMetrics';
import {
  checkHealth,
  fetchModelInfo,
  type HealthResponse,
  type ModelInfoResponse,
} from '../services/apiClient';

export function DashboardPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();

    async function loadBackendStatus() {
      try {
        const h = await checkHealth(controller.signal);
        if (controller.signal.aborted) return;
        setHealth(h);
        if (h.model_loaded) {
          const m = await fetchModelInfo(controller.signal);
          if (controller.signal.aborted) return;
          setModelInfo(m);
        } else {
          setModelInfo(null);
        }
        setError(null);
      } catch (err) {
        if (controller.signal.aborted) return;
        setHealth(null);
        setModelInfo(null);
        setError(
          err instanceof Error ? err.message : 'Unable to reach backend API.'
        );
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    void loadBackendStatus();
    return () => controller.abort();
  }, [refreshTick]);

  const handleRefresh = () => {
    setLoading(true);
    setError(null);
    setRefreshTick((n) => n + 1);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Churn Intelligence Dashboard
          </h2>
          <p className="text-sm text-slate-500">
            Live model health paired with verified v1.0.0 holdout test &amp;
            cross-validation benchmarks.
          </p>
        </div>
        <Button variant="secondary" onClick={handleRefresh} disabled={loading}>
          <RefreshCw className="mr-2 h-4 w-4" />
          Refresh Status
        </Button>
      </div>

      <Card title="Live Backend & Model Health">
        {loading && <LoadingIndicator label="Checking backend health..." />}
        {!loading && error && (
          <div className="space-y-3">
            <ErrorDisplay message={`Backend unavailable: ${error}`} />
          </div>
        )}
        {!loading && !error && health && (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="flex items-center gap-3 rounded-lg bg-slate-50 p-3">
              {health.status === 'healthy' ? (
                <CheckCircle2 className="h-5 w-5 text-emerald-600" />
              ) : (
                <AlertTriangle className="h-5 w-5 text-amber-600" />
              )}
              <div>
                <p className="text-xs text-slate-500">API Status</p>
                <p className="text-sm font-semibold capitalize text-slate-900">
                  {health.status}
                </p>
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Packaged Model</p>
              <p className="text-sm font-semibold text-slate-900">
                {modelInfo
                  ? `${modelInfo.model_name} v${modelInfo.model_version}`
                  : 'Model not loaded'}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Decision Threshold</p>
              <p className="text-sm font-semibold text-slate-900">
                {modelInfo ? modelInfo.decision_threshold.toFixed(2) : 'N/A'}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Expected Features</p>
              <p className="text-sm font-semibold text-slate-900">
                {modelInfo
                  ? `${modelInfo.expected_feature_count} input columns`
                  : 'Unavailable'}
              </p>
            </div>
          </div>
        )}
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <p className="text-xs font-medium text-slate-500">
            Holdout Test ROC-AUC (v1.0.0)
          </p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {V1_TEST_SET_METRICS.rocAuc.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            PR-AUC: {V1_TEST_SET_METRICS.prAuc.toFixed(4)} (Baseline ROC:{' '}
            {BASELINE_TEST_METRICS.rocAuc.toFixed(4)})
          </p>
        </Card>
        <Card>
          <p className="text-xs font-medium text-slate-500">
            Holdout Test Recall @ 0.30
          </p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {(V1_TEST_SET_METRICS.recall * 100).toFixed(2)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            F1: {V1_TEST_SET_METRICS.f1.toFixed(4)} | Precision:{' '}
            {V1_TEST_SET_METRICS.precision.toFixed(4)}
          </p>
        </Card>
        <Card>
          <p className="text-xs font-medium text-slate-500">
            5-Fold OOF PR-AUC (v1.0.0)
          </p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {VALIDATION_OOF_METRICS.prAuc.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            5,634 train rows | Recall:{' '}
            {(VALIDATION_OOF_METRICS.recall * 100).toFixed(2)}%
          </p>
        </Card>
        <Card>
          <p className="text-xs font-medium text-slate-500">
            Dataset Churn Rate
          </p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {DATASET_DISTRIBUTION.churned.pct}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {DATASET_DISTRIBUTION.churned.count.toLocaleString()} of{' '}
            {DATASET_DISTRIBUTION.total.toLocaleString()} customers
          </p>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Top Churn-Increasing Drivers (Log-Odds)">
          <div className="space-y-3">
            {TOP_INCREASING_DRIVERS.map((d) => (
              <div key={d.feature}>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>{d.feature}</span>
                  <span>
                    +{d.coef.toFixed(4)} (OR {d.oddsRatio.toFixed(2)})
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-100">
                  <div
                    className="h-2.5 rounded-full bg-rose-500"
                    style={{ width: `${Math.min((d.coef / 1.3) * 100, 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="mt-3 text-xs text-slate-500">
            Statistical associations from the L1 Logistic Regression model;
            correlation does not imply causation.
          </p>
        </Card>

        <Card title="Top Churn-Decreasing Drivers (Log-Odds)">
          <div className="space-y-3">
            {TOP_DECREASING_DRIVERS.map((d) => (
              <div key={d.feature}>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>{d.feature}</span>
                  <span>
                    {d.coef.toFixed(4)} (OR {d.oddsRatio.toFixed(2)})
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-100">
                  <div
                    className="h-2.5 rounded-full bg-blue-600"
                    style={{
                      width: `${Math.min((Math.abs(d.coef) / 1.3) * 100, 100)}%`,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="mt-3 text-xs text-slate-500">
            Longer tenure and multi-year contracts are associated with lower
            churn odds.
          </p>
        </Card>
      </div>

      <Card title="Exploratory Permutation Importance (Training Set, PR-AUC)">
        <div className="space-y-3">
          {PERMUTATION_IMPORTANCE.map((p) => (
            <div key={p.feature} className="flex items-center gap-4">
              <Activity className="h-4 w-4 text-violet-600 shrink-0" />
              <span className="w-28 text-xs font-medium text-slate-700">
                {p.feature}
              </span>
              <div className="flex-1 h-2.5 rounded-full bg-slate-100">
                <div
                  className="h-2.5 rounded-full bg-violet-600"
                  style={{ width: `${(p.importance / 0.26) * 100}%` }}
                />
              </div>
              <span className="w-16 text-right text-xs font-semibold text-slate-800">
                {p.importance.toFixed(4)}
              </span>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
