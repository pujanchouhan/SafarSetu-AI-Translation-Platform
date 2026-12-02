import React from 'react';
import { motion } from 'framer-motion';

interface SplitTextProps {
  text: string;
  className?: string;
  highlightWords?: string[];
  highlightClassName?: string;
  delay?: number;
  stagger?: number;
}

/**
 * React Bits inspired SplitText component using Framer Motion word reveals.
 */
export const SplitText: React.FC<SplitTextProps> = ({
  text,
  className = '',
  highlightWords = [],
  highlightClassName = 'gradient-text',
  delay = 0.05,
  stagger = 0.055,
}) => {
  const words = text.trim().split(/\s+/);
  const normalizedHighlights = new Set(highlightWords.map((w) => w.toLowerCase()));

  return (
    <span className={`inline-flex flex-wrap gap-x-[0.26em] ${className}`}>
      {words.map((word, idx) => {
        const clean = word.replace(/[^a-zA-Z0-9-]/g, '').toLowerCase();
        const isHighlighted = normalizedHighlights.has(clean);
        return (
          <motion.span
            key={`${word}-${idx}`}
            initial={{ opacity: 0, y: 18, filter: 'blur(6px)' }}
            animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
            transition={{
              duration: 0.48,
              delay: delay + idx * stagger,
              ease: [0.22, 1, 0.36, 1],
            }}
            className={`inline-block ${isHighlighted ? highlightClassName : ''}`}
          >
            {word}
          </motion.span>
        );
      })}
    </span>
  );
};
