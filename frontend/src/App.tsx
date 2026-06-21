import { FormEvent, useMemo, useRef, useState } from 'react'
import './App.css'

type Role = 'user' | 'assistant'

type ChatMessage = {
  id: string
  role: Role
  content: string
  sources?: string[]
  chartUrl?: string
}

const starterQuestions = [
  'What is the current GDP of the US?',
  'What is the unemployment rate in Japan?',
  'What is the current interest rate set by the Federal Reserve?',
  'Plot US unemployment rate over the past 20 years.',
]

const initialMessages: ChatMessage[] = [
  {
    id: 'welcome',
    role: 'assistant',
    content:
      'Ask a macro question and I will route it to the Macro Specialist backend for data retrieval and analysis.',
  },
]

const apiUrl = import.meta.env.VITE_CHAT_API_URL ?? '/chat'

function getResponseText(data: unknown): string {
  if (typeof data === 'string') {
    return data
  }

  if (!data || typeof data !== 'object') {
    return 'The backend returned an empty response.'
  }

  const body = data as Record<string, unknown>
  const candidate =
    body.answer ?? body.response ?? body.message ?? body.content ?? body.text

  if (typeof candidate === 'string') {
    return candidate
  }

  return JSON.stringify(data, null, 2)
}

function getSources(data: unknown): string[] {
  if (!data || typeof data !== 'object') {
    return []
  }

  const sources = (data as Record<string, unknown>).sources
  if (!Array.isArray(sources)) {
    return []
  }

  return sources
    .map((source) => {
      if (typeof source === 'string') {
        return source
      }

      if (source && typeof source === 'object') {
        const record = source as Record<string, unknown>
        return String(record.title ?? record.name ?? record.url ?? '').trim()
      }

      return ''
    })
    .filter(Boolean)
}

function getChartUrl(data: unknown): string | undefined {
  if (!data || typeof data !== 'object') {
    return undefined
  }

  const chartUrl = (data as Record<string, unknown>).chart_url
  return typeof chartUrl === 'string' && chartUrl.trim() ? chartUrl : undefined
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages)
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef<HTMLTextAreaElement>(null)

  const canSend = useMemo(() => input.trim().length > 0 && !isSending, [input, isSending])

  async function sendMessage(question: string) {
    const trimmedQuestion = question.trim()
    if (!trimmedQuestion || isSending) {
      return
    }

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: trimmedQuestion,
    }

    setMessages((current) => [...current, userMessage])
    setInput('')
    setError('')
    setIsSending(true)

    try {
      const response = await fetch(apiUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: trimmedQuestion }),
      })

      const data = await response.json()
      if (!response.ok) {
        const backendMessage =
          data && typeof data === 'object' && 'error' in data
            ? String((data as Record<string, unknown>).error)
            : `Backend returned ${response.status}`
        throw new Error(backendMessage)
      }

      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: getResponseText(data),
        sources: getSources(data),
        chartUrl: getChartUrl(data),
      }

      setMessages((current) => [...current, assistantMessage])
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'Could not reach the Macro Specialist backend.'

      setError(`${message}. Start the backend or set VITE_CHAT_API_URL to its chat endpoint.`)
    } finally {
      setIsSending(false)
      inputRef.current?.focus()
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void sendMessage(input)
  }

  return (
    <main className="app-shell">
      <section className="chat-panel" aria-label="Macro Specialist chat">
        <header className="chat-header">
          <div>
            <p className="eyebrow">Macro Specialist</p>
            <h1>Economic data chat</h1>
          </div>
          <span className="status-pill">FRED + analysis</span>
        </header>

        <div className="message-list" aria-live="polite">
          {messages.map((message) => (
            <article
              className={`message message-${message.role}`}
              key={message.id}
            >
              <p className="message-label">
                {message.role === 'user' ? 'You' : 'Macro Specialist'}
              </p>
              <p className="message-content">{message.content}</p>
              {message.sources && message.sources.length > 0 && (
                <div className="source-list" aria-label="Sources">
                  {message.sources.map((source) => (
                    <span className="source-chip" key={source}>
                      {source}
                    </span>
                  ))}
                </div>
              )}
              {message.chartUrl && (
                <img
                  alt="Generated macroeconomic chart"
                  className="message-chart"
                  src={message.chartUrl}
                />
              )}
            </article>
          ))}

          {isSending && (
            <article className="message message-assistant">
              <p className="message-label">Macro Specialist</p>
              <p className="message-content muted">Looking up the data...</p>
            </article>
          )}
        </div>

        <div className="starter-grid" aria-label="Example questions">
          {starterQuestions.map((question) => (
            <button
              className="starter-button"
              disabled={isSending}
              key={question}
              onClick={() => void sendMessage(question)}
              type="button"
            >
              {question}
            </button>
          ))}
        </div>

        {error && <p className="error-message">{error}</p>}

        <form className="composer" onSubmit={handleSubmit}>
          <textarea
            aria-label="Ask a macroeconomic question"
            disabled={isSending}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                void sendMessage(input)
              }
            }}
            placeholder="Ask about GDP, inflation, unemployment, rates..."
            ref={inputRef}
            rows={2}
            value={input}
          />
          <button disabled={!canSend} type="submit">
            Send
          </button>
        </form>
      </section>
    </main>
  )
}

export default App
