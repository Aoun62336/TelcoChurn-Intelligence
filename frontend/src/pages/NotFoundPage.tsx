import { Link } from 'react-router-dom';
import { Card } from '../components/common/UiComponents';

export function NotFoundPage() {
  return (
    <Card title="404 — Page Not Found">
      <p className="text-sm text-slate-600 mb-4">
        The requested route does not exist.
      </p>
      <Link
        to="/"
        className="text-sm font-medium text-blue-600 hover:underline"
      >
        Return Home
      </Link>
    </Card>
  );
}
