import {
  Activity,
  ArrowRight,
  LayoutDashboard,
  ShieldCheck,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { Card } from '../components/common/UiComponents';
import {
  DATASET_DISTRIBUTION,
  V1_TEST_SET_METRICS,
} from '../data/verifiedMetrics';

export function HomePage() {
  return (
    <div className="space-y-6">
      <Card>
        <div className="space-y-3">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-700">
            <ShieldCheck className="h-3.5 w-3.5" />
            SHA-256 Verified Logistic Regression v1.0.0
          </span>
          <h2 className="text-2xl font-bold text-slate-900">
            Welcome to TelcoChurn Intelligence
          </h2>
          <p className="text-sm text-slate-600 max-w-2xl">
            Predict telecommunications customer churn using a leakage-free,
            L1-regularized Logistic Regression pipeline tuned at a{' '}
            <strong className="font-semibold text-slate-800">0.30</strong>{' '}
            decision threshold for high retention recall.
          </p>
        </div>

        <div className="mt-6 grid gap-4 sm:grid-cols-3">
          <div className="rounded-lg bg-slate-50 p-4">
            <p className="text-xs text-slate-500">Holdout Test ROC-AUC</p>
            <p className="mt-1 text-xl font-bold text-slate-900">
              {V1_TEST_SET_METRICS.rocAuc.toFixed(4)}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 p-4">
            <p className="text-xs text-slate-500">Holdout Test Recall @ 0.30</p>
            <p className="mt-1 text-xl font-bold text-slate-900">
              {(V1_TEST_SET_METRICS.recall * 100).toFixed(2)}%
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 p-4">
            <p className="text-xs text-slate-500">Training Dataset Size</p>
            <p className="mt-1 text-xl font-bold text-slate-900">
              {DATASET_DISTRIBUTION.total.toLocaleString()} records
            </p>
          </div>
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Analytics & Live Health">
          <p className="text-sm text-slate-600 mb-4">
            Inspect live API availability, loaded model metadata, verified
            evaluation benchmarks, and global churn drivers.
          </p>
          <Link
            to="/dashboard"
            className="inline-flex items-center gap-2 text-sm font-medium text-blue-600 hover:underline"
          >
            <LayoutDashboard className="h-4 w-4" />
            Open Dashboard
            <ArrowRight className="h-4 w-4" />
          </Link>
        </Card>

        <Card title="Customer Churn Scoring">
          <p className="text-sm text-slate-600 mb-4">
            Score single 19-feature customer profiles with per-customer risk
            drivers or run batch predictions up to 100 records.
          </p>
          <Link
            to="/predictions"
            className="inline-flex items-center gap-2 text-sm font-medium text-blue-600 hover:underline"
          >
            <Activity className="h-4 w-4" />
            Run Predictions
            <ArrowRight className="h-4 w-4" />
          </Link>
        </Card>
      </div>
    </div>
  );
}
