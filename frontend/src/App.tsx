import { useEffect, useState } from 'react';
import { BenchmarkPage } from './pages/BenchmarkPage';
import { LandmarkCheckPage } from './pages/LandmarkCheckPage';
import { MonitorPage } from './pages/MonitorPage';

/**
 * Minimal hash routing: #/ = monitoring; development only: #/benchmark (YOLO variants),
 * #/landmarks (MediaPipe check).
 */
export function App() {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash);
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  if (hash === '#/benchmark' && import.meta.env.DEV) return <BenchmarkPage />;
  if (hash === '#/landmarks' && import.meta.env.DEV) return <LandmarkCheckPage />;
  return <MonitorPage />;
}
