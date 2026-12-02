import { useEffect, useState } from 'react';
import { phrasebookApi } from '../services/api';
import type { EmergencyGroup, PhraseItem } from '../types';

const PHRASEBOOK_CACHE_KEY = 'safarsetu_offline_phrasebook_v1';
const EMERGENCY_CACHE_PREFIX = 'safarsetu_offline_emergency_v1_';

export function useOnlineStatus() {
  const [isOnline, setIsOnline] = useState<boolean>(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );

  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  return isOnline;
}

export async function fetchPhrasebookWithOfflineFallback(): Promise<{
  phrases: PhraseItem[];
  categories: string[];
  fromCache: boolean;
}> {
  try {
    const data = await phrasebookApi.list();
    localStorage.setItem(PHRASEBOOK_CACHE_KEY, JSON.stringify(data));
    return { phrases: data.phrases, categories: data.categories, fromCache: false };
  } catch {
    const raw = localStorage.getItem(PHRASEBOOK_CACHE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as { phrases: PhraseItem[]; categories: string[] };
      return { phrases: parsed.phrases || [], categories: parsed.categories || [], fromCache: true };
    }
    throw new Error('Phrasebook unavailable offline and no cached copy was found.');
  }
}

export async function fetchEmergencyWithOfflineFallback(language: string): Promise<{
  groups: EmergencyGroup[];
  helplines: Array<{ label: string; number: string }>;
  fromCache: boolean;
}> {
  const cacheKey = `${EMERGENCY_CACHE_PREFIX}${language}`;
  try {
    const data = await phrasebookApi.getEmergency(language);
    localStorage.setItem(cacheKey, JSON.stringify(data));
    return { groups: data.groups, helplines: data.helplines, fromCache: false };
  } catch {
    const raw = localStorage.getItem(cacheKey);
    if (raw) {
      const parsed = JSON.parse(raw) as {
        groups: EmergencyGroup[];
        helplines: Array<{ label: string; number: string }>;
      };
      return {
        groups: parsed.groups || [],
        helplines: parsed.helplines || [],
        fromCache: true,
      };
    }
    throw new Error('Emergency phrases unavailable offline and no cached copy was found.');
  }
}
