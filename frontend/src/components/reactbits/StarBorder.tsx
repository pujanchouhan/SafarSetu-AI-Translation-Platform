import React from 'react';

interface StarBorderProps {
  children: React.ReactNode;
  className?: string;
  color?: string;
  speed?: string;
}

/**
 * React Bits inspired StarBorder wrapper adding animated orbital light edges.
 */
export const StarBorder: React.FC<StarBorderProps> = ({
  children,
  className = '',
  color = '#EF4444',
  speed = '5.5s',
}) => {
  return (
    <div className={`relative inline-block overflow-hidden rounded-xl p-[1px] ${className}`}>
      <div
        aria-hidden="true"
        className="pointer-events-none absolute w-[260%] h-[55%] opacity-75 bottom-[-14px] right-[-180%] rounded-full"
        style={{
          background: `radial-gradient(circle, ${color}, transparent 25%)`,
          animation: `safar-star-movement-bottom ${speed} linear infinite alternate`,
        }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute w-[260%] h-[55%] opacity-75 top-[-14px] left-[-180%] rounded-full"
        style={{
          background: `radial-gradient(circle, #D4D4D8, transparent 25%)`,
          animation: `safar-star-movement-top ${speed} linear infinite alternate`,
        }}
      />
      <div className="relative z-10 rounded-[11px]">{children}</div>
    </div>
  );
};
