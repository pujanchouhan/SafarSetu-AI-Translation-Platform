import React from 'react';

interface ShinyTextProps {
  text: string;
  className?: string;
}

/**
 * React Bits inspired ShinyText animated metallic highlight text.
 */
export const ShinyText: React.FC<ShinyTextProps> = ({ text, className = '' }) => {
  return <span className={`shiny-text inline-block ${className}`}>{text}</span>;
};
