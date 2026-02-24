import { useState, useEffect } from 'react'
import type { ScreenResponse } from '../services/api'

const QUEUE_KEY = 'retinai_offline_queue'

export function useOfflineQueue() {
  const [queue, setQueue] = useState<ScreenResponse[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(QUEUE_KEY) ?? '[]')
    } catch { return [] }
  })

  useEffect(() => {
    localStorage.setItem(QUEUE_KEY, JSON.stringify(queue))
  }, [queue])

  const enqueue = (r: ScreenResponse) => setQueue(q => [...q, r])
  const clear = () => setQueue([])

  return { queue, enqueue, clear, count: queue.length }
}
