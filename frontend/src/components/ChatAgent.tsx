/**
 * CX Pulse 2026 - AI Agent Chat Component
 * Interactive chat interface with tool calling visualization
 */

'use client';

import { useState, useRef, useEffect, useCallback } from 'react';
import { 
  Send, Bot, User, Zap, Database, Map, 
  FileDownloader, AlertTriangle, CheckCircle, XCircle,
  Loader2, ChevronDown, ChevronUp, Terminal,
  Copy, ExternalLink, MessageSquare
} from 'lucide-react';
import { useAppStore } from '@/store';
import { Button } from '@/components/ui/Button';
import { Card, CardContent } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { Input } from '@/components/ui/Input';
import { cn, formatNumber } from '@/lib/utils';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system' | 'tool';
  content: string;
  timestamp: Date;
  toolCalls?: ToolCall[];
  toolResult?: any;
  uiActions?: any[];
  requiresConfirmation?: boolean;
  confirmationContext?: any;
}

interface ToolCall {
  id: string;
  name: string;
  arguments: any;
  result?: any;
}

interface ConfirmationDialogProps {
  isOpen: boolean;
  title: string;
  message: string;
  onConfirm: () => void;
  onCancel: () => void;
  loading?: boolean;
}

function ConfirmationDialog({ isOpen, title, message, onConfirm, onCancel, loading }: ConfirmationDialogProps) {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 animate-fade-in">
      <div className="bg-white rounded-xl shadow-xl max-w-md w-full mx-4 animate-slide-in">
        <div className="p-6">
          <div className="flex items-center gap-3 mb-4">
            <AlertTriangle className="w-6 h-6 text-amber-500 flex-shrink-0" />
            <h3 className="text-lg font-semibold text-gray-900">{title}</h3>
          </div>
          <p className="text-gray-600 mb-6 whitespace-pre-line">{message}</p>
          <div className="flex gap-3 justify-end">
            <Button variant="ghost" onClick={onCancel} disabled={loading}>
              Cancel
            </Button>
            <Button variant="danger" onClick={onConfirm} disabled={loading} className="flex-1">
              {loading && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
              Confirm
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

function ToolCallCard({ toolCall, isExpanded, onToggle }: { 
  toolCall: ToolCall; 
  isExpanded: boolean; 
  onToggle: () => void 
}) {
  const toolIcons: Record<string, React.ReactNode> = {
    get_zone_diagnostics: <Map className="w-4 h-4" />,
    explain_client_churn: <User className="w-4 h-4" />,
    compare_zones_or_periods: <Database className="w-4 h-4" />,
    filter_map_view: <Map className="w-4 h-4" />,
    prepare_population_export: <FileDownloader className="w-4 h-4" />,
    create_curative_action: <AlertTriangle className="w-4 h-4" />,
  };

  const Icon = toolIcons[toolCall.name] || <Zap className="w-4 h-4" />;

  return (
    <div className="border border-gray-200 rounded-lg bg-gray-50 overflow-hidden">
      <button
        onClick={onToggle}
        className="w-full px-4 py-3 flex items-center gap-3 text-left hover:bg-gray-100 transition-colors"
      >
        <div className="flex items-center gap-2 text-primary-600">
          <Icon />
          <span className="font-medium text-sm">{toolCall.name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}</span>
          <Badge variant="info" size="sm">Executing...</Badge>
        </div>
        <ChevronDown className={cn('w-4 h-4 text-gray-400 transition-transform', isExpanded && 'rotate-180')} />
      </button>

      {isExpanded && (
        <div className="p-4 border-t border-gray-200 bg-white">
          <div className="mb-3">
            <span className="text-xs font-medium text-gray-500 uppercase tracking-wide">Arguments</span>
            <pre className="mt-1 p-3 bg-gray-100 rounded text-xs text-gray-700 overflow-x-auto max-h-40 overflow-y-auto">
              {JSON.stringify(toolCall.arguments, null, 2)}
            </pre>
          </div>
          {toolCall.result && (
            <div>
              <span className="text-xs font-medium text-gray-500 uppercase tracking-wide">Result</span>
              <pre className="mt-1 p-3 bg-green-50 rounded text-xs text-green-800 overflow-x-auto max-h-60 overflow-y-auto">
                {JSON.stringify(toolCall.result, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function MessageBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === 'user';
  const isTool = message.role === 'tool';

  if (isTool) {
    return null; // Tool results shown in tool call cards
  }

  return (
    <div className={cn('flex gap-3 animate-fade-in', isUser && 'flex-row-reverse')}>
      <div className={cn('flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center', isUser ? 'bg-primary-100' : 'bg-gray-100')}>
        {isUser ? (
          <User className="w-4 h-4 text-primary-600" />
        ) : (
          <Bot className="w-4 h-4 text-gray-600" />
        )}
      </div>
      <div className={cn('max-w-[70%]', isUser ? 'text-right' : 'text-left')}>
        <div className={cn(
          'px-4 py-2 rounded-2xl text-sm',
          isUser ? 'bg-primary-600 text-white rounded-tr-sm' : 'bg-gray-100 text-gray-900 rounded-tl-sm'
        )}>
          <div className="whitespace-pre-wrap">{message.content}</div>
        </div>
        <div className={cn('flex items-center gap-2 mt-1 text-xs text-gray-400', isUser && 'justify-end')}>
          <span>{message.timestamp.toLocaleTimeString()}</span>
        </div>
        
        {/* Tool Calls */}
        {message.toolCalls && message.toolCalls.length > 0 && (
          <div className="mt-2 space-y-2">
            {message.toolCalls.map((tc, idx) => (
              <ToolCallCard key={`${tc.id}-${idx}`} toolCall={tc} isExpanded={false} onToggle={() => {}} />
            ))}
          </div>
        }}

        {/* UI Actions Indicators */}
        {message.uiActions && message.uiActions.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {message.uiActions.map((action, idx) => (
              <Badge key={idx} variant="info" size="sm" className="gap-1">
                <ExternalLink className="w-3 h-3" />
                {action.type?.replace(/_/g, ' ') || 'UI Action'}
              </Badge>
            ))}
          </div>
        )}

        {/* Confirmation Required */}
        {message.requiresConfirmation && message.confirmationContext && (
          <ConfirmationPrompt context={message.confirmationContext} />
        )}
      </div>
    </div>
  );
}

function ConfirmationPrompt({ context }: { context: any }) {
  const [showDialog, setShowDialog] = useState(true);
  const [loading, setLoading] = useState(false);

  const handleConfirm = async () => {
    setLoading(true);
    try {
      if (context.tool === 'prepare_population_export' && context.export_id) {
        const res = await fetch('/api/agent/confirm', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ export_id: context.export_id, confirmed: true })
        });
        const data = await res.json();
        if (data.success && data.data?.csv_content) {
          // Trigger download
          const blob = new Blob([data.data.csv_content], { type: 'text/csv' });
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = data.data.filename;
          a.click();
          URL.revokeObjectURL(url);
        }
      } else if (context.tool === 'create_curative_action' && context.action_id) {
        const res = await fetch('/api/agent/confirm', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action_id: context.action_id, confirmed: true })
        });
        const data = await res.json();
      }
      setShowDialog(false);
    } catch (e) {
      console.error('Confirmation error:', e);
    } finally {
      setLoading(false);
    }
  };

  const handleCancel = () => {
    setShowDialog(false);
    // Could also call confirm API with confirmed: false
  };

  return (
    <>
      <div className="mt-3 p-3 bg-amber-50 border border-amber-200 rounded-lg">
        <div className="flex items-start gap-2">
          <AlertTriangle className="w-5 h-5 text-amber-500 flex-shrink-0 mt-0.5" />
          <div className="flex-1 text-sm text-amber-800 whitespace-pre-line">
            {context.confirmation_message}
          </div>
        </div>
        <div className="mt-3 flex gap-2 justify-end">
          <Button variant="ghost" size="sm" onClick={() => setShowDialog(false)}>
            Cancel
          </Button>
          <Button variant="danger" size="sm" onClick={handleConfirm} disabled={loading}>
            {loading ? <Loader2 className="w-4 h-4 mr-1 animate-spin" /> : ''} Confirm
          </Button>
        </div>
      </div>
    </>
  );
}

export function ChatAgent() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isOpen, setIsOpen] = useState(true);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const { sidebarOpen } = useAppStore();

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Welcome message
  useEffect(() => {
    if (messages.length === 0) {
      setMessages([{
        id: 'welcome',
        role: 'assistant',
        content: `Welcome to the **CX Pulse 2026 AI Agent**! 🎯

I can help you with:

• **Explain zones** — "Why is Kasserine red?" → diagnoses root cause (saturation/availability/coverage)
• **Explain customers** — "Why is CUST_001234 at risk?" → QoE/QoS/Behavioral breakdown + SHAP drivers
• **Compare** — "Compare Sfax vs Tunis" or "This month vs last month"
• **Map control** — "Show me Sfax", "Filter for Maxbox customers"
• **Export populations** — "Export high-churn customers in Sfax" (requires confirmation)
• **Create actions** — "Add capacity upgrade for Site KSR-014" (requires confirmation)

**Data sources:** M1-M10 Calculation Engine outputs (radio KPIs, SmartCare QoE, BSS, Complaints, Churn ML, etc.)

What would you like to investigate?`,
        timestamp: new Date(),
      }]);
    }
  }, []);

  const sendMessage = useCallback(async () => {
    if (!input.trim() || isLoading) return;

    const userMessage: ChatMessage = {
      id: `msg-${Date.now()}`,
      role: 'user',
      content: input,
      timestamp: new Date(),
    };

    setMessages(prev => [...prev, userMessage]);
    const currentInput = input;
    setInput('');
    setIsLoading(true);

    try {
      const response = await fetch('/api/agent/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: [
            ...messages.map(m => ({ role: m.role, content: m.content, tool_calls: m.toolCalls })),
            { role: 'user', content: currentInput }
          ],
          model: 'gemini-1.5-pro',
          temperature: 0.1,
          max_tokens: 4000,
        }),
      });

      const data = await response.json();

      const assistantMessage: ChatMessage = {
        id: `msg-${Date.now()}`,
        role: 'assistant',
        content: data.message,
        timestamp: new Date(),
        toolCalls: data.tool_calls,
        uiActions: data.ui_actions,
        requiresConfirmation: data.requires_confirmation,
        confirmationContext: data.confirmation_context,
      };

      setMessages(prev => [...prev, assistantMessage]);

      // Handle UI actions
      if (data.ui_actions && data.ui_actions.length > 0) {
        // The parent component will handle these via props/callbacks
        window.dispatchEvent(new CustomEvent('cx-pulse-ui-action', { detail: data.ui_actions }));
      }

    } catch (error) {
      console.error('Chat error:', error);
      setMessages(prev => [...prev, {
        id: `msg-${Date.now()}`,
        role: 'assistant',
        content: 'Sorry, I encountered an error. Please try again or check if the agent service is running.',
        timestamp: new Date(),
      }]);
    } finally {
      setIsLoading(false);
    }
  }, [input, messages]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const suggestedPrompts = [
    "Why is Kasserine red?",
    "Explain churn for CUST_001234",
    "Compare Sfax vs Tunis",
    "Show me Sfax on the map",
    "Export high-risk customers in Sfax",
    "Create action for Site KSR-014",
  ];

  return (
    <div className={cn(
      'flex flex-col h-full bg-white border-l border-gray-200 transition-all duration-300',
      isOpen ? 'w-96 lg:w-[400px]' : 'w-16'
    )}>
      {/* Header */}
      <div className="flex items-center justify-between p-4 border-b border-gray-200">
        <div className={cn('flex items-center gap-3', !isOpen && 'justify-center')}>
          <div className="w-8 h-8 bg-gradient-to-br from-primary-600 to-blue-600 rounded-lg flex items-center justify-center">
            <Bot className="w-5 h-5 text-white" />
          </div>
          {isOpen && (
            <div>
              <h2 className="font-semibold text-gray-900">CX Pulse Agent</h2>
              <p className="text-xs text-gray-500">Explain & Act Assistant</p>
            </div>
          )}
        </div>
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setIsOpen(!isOpen)}
          className={cn('p-1', !isOpen && 'ml-auto')}
          aria-label={isOpen ? 'Collapse chat' : 'Expand chat'}
        >
          {isOpen ? <ChevronLeft className="w-5 h-5" /> : <ChevronRight className="w-5 h-5" />}
        </Button>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4" ref={messagesEndRef}>
        {messages.map((message, idx) => (
          <MessageBubble key={`${message.id}-${idx}`} message={message} />
        ))}
        {isLoading && (
          <div className="flex gap-3 animate-fade-in">
            <div className="w-8 h-8 bg-gray-100 rounded-full flex items-center justify-center">
              <Bot className="w-4 h-4 text-gray-600" />
            </div>
            <div className="flex-1 max-w-[70%]">
              <div className="bg-gray-100 rounded-2xl rounded-tl-sm px-4 py-2">
                <div className="flex gap-1">
                  <div className="w-8 h-4 bg-gray-200 rounded animate-pulse"></div>
                  <div className="w-12 h-4 bg-gray-200 rounded animate-pulse" style={{animationDelay: '0.1s'}}></div>
                  <div className="w-6 h-4 bg-gray-200 rounded animate-pulse" style={{animationDelay: '0.2s'}}></div>
                </div>
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {isOpen && (
        <>
          {/* Suggested Prompts */}
          <div className="px-4 pb-2 flex flex-wrap gap-1 border-t border-gray-100">
            {suggestedPrompts.map((prompt, idx) => (
              <Button
                key={idx}
                variant="ghost"
                size="sm"
                className="h-auto px-3 py-1.5 text-xs text-left"
                onClick={() => { setInput(prompt); sendMessage(); }}
              >
                {prompt}
              </Button>
            ))}
          </div>

          {/* Input */}
          <div className="p-4 border-t border-gray-200">
            <div className="flex gap-2">
              <textarea
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask about zones, customers, comparisons..."
                className="flex-1 min-h-[44px] max-h-32 px-4 py-2 text-sm border border-gray-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-primary-500 resize-none"
                disabled={isLoading}
                rows={1}
              />
              <Button
                onClick={sendMessage}
                disabled={!input.trim() || isLoading}
                size="md"
                className="h-[44px] w-[44px] flex-shrink-0"
                aria-label="Send message"
              >
                <Send className="w-5 h-5" />
              </Button>
            </div>
          </div>
        </>}
      {(!isOpen) && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 w-16">
          <Button
            variant="primary"
            size="sm"
            className="w-full"
            onClick={() => setIsOpen(true)}
          >
            <MessageSquare className="w-4 h-4" />
          </Button>
        </div>
      )}
    </div>
  );
}