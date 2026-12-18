import { expect, test } from '@playwright/test';

test('Dashboard displays live backend health and model info, and Predictions submits to real backend', async ({
  page,
}) => {
  // 1. Open Dashboard and verify live backend health & model info
  await page.goto('/dashboard');
  await expect(page.getByText('Churn Intelligence Dashboard')).toBeVisible();
  await expect(page.getByText('healthy', { exact: true })).toBeVisible();
  await expect(page.getByText('TelcoChurn-LogisticRegression v1.0.0')).toBeVisible();

  // 2. Navigate to Predictions and submit valid customer record
  await page.getByRole('link', { name: 'Predictions' }).click();
  await expect(page.getByText('Customer Churn Prediction')).toBeVisible();
  await page.getByRole('button', { name: 'Predict Churn' }).click();

  // 3. Verify real backend prediction result and risk drivers are displayed
  await expect(page.getByText('Prediction Result & Risk Drivers')).toBeVisible();
  await expect(page.getByText('Churn (1)')).toBeVisible();
  await expect(page.getByText('70.79%')).toBeVisible();
  await expect(page.getByText('Top Churn-Increasing Contributors (Log-Odds)')).toBeVisible();

  // 4. Test invalid input (tenure = -1)
  await page.getByLabel('Tenure (months)').fill('-1');
  await page.getByRole('button', { name: 'Predict Churn' }).click();
  await expect(
    page.getByText('Numeric fields (tenure, MonthlyCharges, TotalCharges) must be >= 0.')
  ).toBeVisible();
});
