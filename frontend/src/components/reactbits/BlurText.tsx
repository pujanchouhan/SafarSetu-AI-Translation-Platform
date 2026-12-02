import React from 'react';
import { motion } from 'framer-motion';

interface BlurTextProps {
  text: string;
  className?: string;
  delay?: number;
  stagger?: number;
  animateOnView?: boolean;
}

/**
 * React Bits inspired BlurText component revealing words smoothly from blur to sharp focus.
 */
export const BlurText: React.FC<BlurTextProps> = ({
  text,
  className = '',
  delay = 0.12,
  stagger = 0.03,
  animateOnView = false,
}) => {
  const words = text.trim().split(/\s+/);

  const containerProps = animateOnView
    ? {
        initial: 'hidden',
        whileInView: 'visible',
        viewport: { once: true, amount: 0.25 },
      }
    : {
        initial: 'hidden',
        animate: 'visible',
      };

  return (
    <motion.p
      {...containerProps}
      variants={{
        hidden: {},
        visible: {
          transition: {
            delayChildren: delay,
            staggerChildren: stagger,
          },
        },
      }}
      className={className}
    >
      {words.map((word, idx) => (
        <motion.span
          key={`${word}-${idx}`}
          variants={{
            hidden: { opacity: 0, y: 8, filter: 'blur(8px)' },
            visible: {
              opacity: 1,
              y: 0,
              filter: 'blur(0px)',
              transition: { duration: 0.42, ease: [0.22, 1, 0.36, 1] },
            },
          }}
          className="inline-block mr-[0.27em]"
        >
          {word}
        </motion.span>
      ))}
    </motion.p>
  );
};
