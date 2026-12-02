import React from 'react';

/**
 * Carbon Grey & Crimson Aurora atmospheric backdrop for SafarSetu.
 */
export const AuroraBackground: React.FC<{ subtle?: boolean }> = ({ subtle = false }) => {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 overflow-hidden z-0"
    >
      <div className="absolute inset-0 bg-[#090A0D]" />
      <div className="absolute inset-0 safar-grid-bg opacity-65" />

      {/* Top scarlet crimson aurora lobe */}
      <div
        className={`absolute -top-44 -left-24 w-[680px] h-[540px] rounded-full blur-[145px] ${
          subtle ? 'opacity-18' : 'opacity-32'
        }`}
        style={{
          background: 'radial-gradient(circle, rgba(220,38,38,0.52) 0%, rgba(153,27,27,0.28) 50%, transparent 75%)',
          animation: 'safar-aurora-drift 14s ease-in-out infinite',
        }}
      />

      {/* Right charcoal-crimson sheen lobe */}
      <div
        className={`absolute top-1/4 -right-32 w-[620px] h-[520px] rounded-full blur-[145px] ${
          subtle ? 'opacity-14' : 'opacity-24'
        }`}
        style={{
          background: 'radial-gradient(circle, rgba(239,68,68,0.42) 0%, rgba(113,113,122,0.2) 55%, transparent 78%)',
          animation: 'safar-aurora-drift 18s ease-in-out infinite reverse',
        }}
      />

      {/* Bottom subtle graphite depth glow */}
      <div
        className={`absolute -bottom-48 left-1/3 w-[560px] h-[420px] rounded-full blur-[145px] ${
          subtle ? 'opacity-12' : 'opacity-22'
        }`}
        style={{
          background: 'radial-gradient(circle, rgba(161,161,170,0.26) 0%, transparent 70%)',
        }}
      />
    </div>
  );
};
