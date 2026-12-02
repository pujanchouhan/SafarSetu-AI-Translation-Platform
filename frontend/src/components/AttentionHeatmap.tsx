import React from 'react';

interface Props {
  sourceTokens: string[];
  targetTokens: string[];
  attentionMatrix: number[][];
  title?: string;
}

export const AttentionHeatmap: React.FC<Props> = ({
  sourceTokens,
  targetTokens,
  attentionMatrix,
  title = 'Attention Alignment Heatmap',
}) => {
  if (!attentionMatrix.length || !sourceTokens.length || !targetTokens.length) {
    return (
      <div className="rounded-xl border border-white/10 bg-[#090A0D]/80 p-6 text-center text-sm text-[#9CA3AF]">
        Attention alignment weights are available when translating with Bahdanau or Luong Attention.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h4 className="text-sm font-semibold text-[#F9FAFB]">{title}</h4>
        <div className="flex items-center gap-2 text-xs text-[#9CA3AF] font-mono">
          <span>0.0</span>
          <div className="h-2.5 w-24 rounded-full bg-gradient-to-r from-[#17191F] via-[#EF4444] to-[#F87171]" />
          <span>1.0</span>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-white/10 bg-[#090A0D] p-4">
        <table className="border-collapse text-xs">
          <thead>
            <tr>
              <th className="p-2 text-left text-[#9CA3AF] font-medium">Target \ Source</th>
              {sourceTokens.map((src, sIdx) => (
                <th
                  key={`src-${sIdx}`}
                  className="p-2 font-mono text-[#D1D5DB] font-medium text-center min-w-[58px]"
                >
                  {src}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {targetTokens.map((tgt, tIdx) => {
              const row = attentionMatrix[tIdx] || [];
              return (
                <tr key={`tgt-${tIdx}`}>
                  <td className="p-2 pr-4 font-medium text-[#F9FAFB] whitespace-nowrap">{tgt}</td>
                  {sourceTokens.map((_, sIdx) => {
                    const weight = Number(row[sIdx] ?? 0);
                    const intensity = Math.min(Math.max(weight, 0), 1);
                    const bgColor =
                      intensity > 0.55
                        ? `rgba(239, 68, 68, ${0.24 + intensity * 0.65})`
                        : `rgba(161, 161, 170, ${0.08 + intensity * 0.78})`;
                    return (
                      <td key={`cell-${tIdx}-${sIdx}`} className="p-0.5">
                        <div
                          title={`"${tgt}" ← "${sourceTokens[sIdx]}": ${weight.toFixed(3)}`}
                          style={{ backgroundColor: bgColor }}
                          className="h-9 min-w-[54px] rounded-md flex items-center justify-center font-mono text-[11px] text-white/95 border border-white/5 transition-transform hover:scale-105"
                        >
                          {weight.toFixed(2)}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
