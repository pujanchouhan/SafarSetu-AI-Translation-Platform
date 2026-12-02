import React, { useEffect, useState } from 'react';

interface CountUpProps {
  to: number;
  durationMs?: number;
  suffix?: string;
  className?: string;
}

/**
 * React Bits inspired CountUp numeric ticker.
 */
export const CountUp: React.FC<CountUpProps> = ({
  to,
  durationMs = 850,
  suffix = '',
  className = '',
}) => {
  const [val, setVal] = useState(0);

  useEffect(() => {
    let rafId = 0;
    const start = performance.now();
    const target = Number.isFinite(to) ? to : 0;

    const tick = (now: number) => {
      const elapsed = now - start;
      const t = Math.min(elapsed / durationMs, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      setVal(Math.round(target * eased));
      if (t < 1) {
        rafId = requestAnimationFrame(tick);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [to, durationMs]);

  return (
    <span className={className}>
      {val.toLocaleString()}
      {suffix}
    </span>
  );
};
