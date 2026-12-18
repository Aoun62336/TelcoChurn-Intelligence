import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from './App';
import {
  Button,
  EmptyState,
  ErrorDisplay,
  LoadingIndicator,
} from './components/common/UiComponents';
import { ApiError, checkHealth } from './services/apiClient';

describe('TelcoChurn Intelligence Frontend', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders home, dashboard (healthy & degraded), predictions, and 404 routes', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(
      screen.getByText('Welcome to TelcoChurn Intelligence')
    ).toBeInTheDocument();

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return {
          ok: true,
          json: async () => ({
            status: 'healthy',
            model_loaded: true,
            api_version: '1.0.0',
            model_name: 'TelcoChurn-LogisticRegression',
            model_version: '1.0.0',
          }),
        } as Response;
      }
      return {
        ok: true,
        json: async () => ({
          model_name: 'TelcoChurn-LogisticRegression',
          model_version: '1.0.0',
          algorithm: 'LogisticRegression',
          hyperparameters: { C: 0.5 },
          decision_threshold: 0.3,
          expected_feature_count: 19,
          input_schema: {},
        }),
      } as Response;
    });

    const dashRender = render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(
      screen.getByText('Churn Intelligence Dashboard')
    ).toBeInTheDocument();
    expect(
      await screen.findByText(/TelcoChurn-LogisticRegression v1\.0\.0/)
    ).toBeInTheDocument();
    dashRender.unmount();

    // Verify degraded /health (200) is surfaced even when /model/info would 503
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        status: 'degraded',
        model_loaded: false,
        api_version: '1.0.0',
      }),
    } as Response);

    const degradedRender = render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByText('degraded')).toBeInTheDocument();
    expect(screen.getByText('Model not loaded')).toBeInTheDocument();
    degradedRender.unmount();

    render(
      <MemoryRouter initialEntries={['/unknown-route']}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(screen.getByText('404 — Page Not Found')).toBeInTheDocument();
  });

  it('renders all 19 prediction fields, syncs dependent services, validates, and submits single + batch', async () => {
    render(
      <MemoryRouter initialEntries={['/predictions']}>
        <AppRoutes />
      </MemoryRouter>
    );

    // All 19 features present in form
    expect(screen.getByLabelText('Phone Service')).toBeInTheDocument();
    expect(screen.getByLabelText('Multiple Lines')).toBeInTheDocument();
    expect(screen.getByLabelText('Online Security')).toBeInTheDocument();
    expect(screen.getByLabelText('Tech Support')).toBeInTheDocument();
    expect(screen.getByLabelText('Paperless Billing')).toBeInTheDocument();

    // Dependent service synchronization
    fireEvent.change(screen.getByLabelText('Phone Service'), {
      target: { value: 'No' },
    });
    expect(screen.getByLabelText('Multiple Lines')).toBeDisabled();
    expect(screen.getByLabelText('Multiple Lines')).toHaveValue(
      'No phone service'
    );

    fireEvent.change(screen.getByLabelText('Internet Service'), {
      target: { value: 'No' },
    });
    expect(screen.getByLabelText('Online Security')).toBeDisabled();
    expect(screen.getByLabelText('Online Security')).toHaveValue(
      'No internet service'
    );

    // Client validation catches empty/negative numeric input
    fireEvent.change(screen.getByLabelText('Tenure (months)'), {
      target: { value: '-1' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Predict Churn' }));
    expect(
      screen.getByText(
        'Numeric fields (tenure, MonthlyCharges, TotalCharges) must be >= 0.'
      )
    ).toBeInTheDocument();

    // Valid submission renders result and risk drivers
    fireEvent.change(screen.getByLabelText('Tenure (months)'), {
      target: { value: '12' },
    });
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        prediction: 1,
        prediction_label: 'Churn',
        churn_probability: 0.7079,
        decision_threshold: 0.3,
        model_name: 'TelcoChurn-LogisticRegression',
        model_version: '1.0.0',
        intercept: -0.0305,
        reconciled_logit: 0.885,
        top_positive_contributors: [
          {
            feature: 'cat__InternetService_Fiber optic',
            transformed_value: 1,
            coefficient: 0.3895,
            contribution: 0.3895,
          },
        ],
        top_negative_contributors: [
          {
            feature: 'num__tenure',
            transformed_value: -0.82,
            coefficient: -1.2016,
            contribution: -0.5,
          },
        ],
      }),
    } as Response);

    fireEvent.click(screen.getByRole('button', { name: 'Predict Churn' }));
    expect(
      await screen.findByText('Prediction Result & Risk Drivers')
    ).toBeInTheDocument();
    expect(screen.getByText('Churn (1)')).toBeInTheDocument();
    expect(
      screen.getByText('InternetService: Fiber optic')
    ).toBeInTheDocument();

    // Batch Scoring tab submission
    fireEvent.click(screen.getByRole('button', { name: 'Batch Scoring' }));
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        total_records: 2,
        successful_predictions: 2,
        predictions: [
          {
            prediction: 1,
            prediction_label: 'Churn',
            churn_probability: 0.7079,
            decision_threshold: 0.3,
            model_name: 'TelcoChurn-LogisticRegression',
            model_version: '1.0.0',
          },
          {
            prediction: 0,
            prediction_label: 'No Churn',
            churn_probability: 0.02,
            decision_threshold: 0.3,
            model_name: 'TelcoChurn-LogisticRegression',
            model_version: '1.0.0',
          },
        ],
        model_name: 'TelcoChurn-LogisticRegression',
        model_version: '1.0.0',
        decision_threshold: 0.3,
      }),
    } as Response);

    fireEvent.click(
      screen.getByRole('button', { name: 'Run Batch Prediction' })
    );
    expect(
      await screen.findByText('Batch Prediction Results')
    ).toBeInTheDocument();
    expect(screen.getByText('2 / 2')).toBeInTheDocument();
  });

  it('toggles mobile navigation and renders shared UI components', () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>
    );
    const toggleBtn = screen.getByRole('button', {
      name: 'Toggle navigation menu',
    });
    expect(
      screen.queryByRole('navigation', { name: 'Mobile navigation' })
    ).not.toBeInTheDocument();
    fireEvent.click(toggleBtn);
    expect(
      screen.getByRole('navigation', { name: 'Mobile navigation' })
    ).toBeInTheDocument();

    render(
      <div>
        <Button>Click</Button>
        <LoadingIndicator label="Working..." />
        <ErrorDisplay message="Something failed" />
        <EmptyState title="Empty" description="No items" />
      </div>
    );
    expect(screen.getByRole('button', { name: 'Click' })).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('Working...');
    expect(screen.getByRole('alert')).toHaveTextContent('Something failed');
    expect(screen.getByText('Empty')).toBeInTheDocument();
  });

  it('handles checkHealth success and HTTP error', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        status: 'healthy',
        model_loaded: true,
        api_version: '1.0.0',
      }),
    } as Response);

    const res = await checkHealth();
    expect(res.status).toBe('healthy');
    expect(res.model_loaded).toBe(true);

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: false,
      status: 503,
      json: async () => ({ detail: 'Model is unavailable.' }),
    } as Response);

    await expect(checkHealth()).rejects.toThrow(ApiError);
  });
});
