"""Conversation history tracking and management"""

from collections import defaultdict, deque
from datetime import datetime
from typing import List, Dict, Optional
import json
import logging

logger = logging.getLogger(__name__)

class ConversationHistory:
    """Track conversation history with session management and context optimization"""
    
    def __init__(self, max_turns: int = 10, persist_dir: Optional[str] = None):
        """
        Initialize conversation history
        
        Args:
            max_turns: Maximum number of turns to keep in memory
            persist_dir: Directory to persist history (optional)
        """
        self.history = deque(maxlen=max_turns)
        self.max_turns = max_turns
        self.persist_dir = persist_dir
        self.session_id = self._generate_session_id()
        self.start_time = datetime.now()
        self.metadata = {}
        
        # Session management
        self.sessions = defaultdict(lambda: deque(maxlen=max_turns))
        self.session_metadata = {}
    
    def _generate_session_id(self) -> str:
        """Generate unique session ID"""
        return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def add_interaction(self, query: str, answer: str, sources: List[Dict] = None, session_id: str = "default"):
        """Add a query-answer interaction to history with session tracking"""
        turn = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'answer': answer,
            'sources': sources or [],
            'query_length': len(query.split()),
            'answer_length': len(answer.split())
        }
        self.history.append(turn)
        self.sessions[session_id].append(turn)
        
        # Update session metadata
        if session_id not in self.session_metadata:
            self.session_metadata[session_id] = {
                'created': datetime.now().isoformat(),
                'turn_count': 0
            }
        self.session_metadata[session_id]['turn_count'] += 1
        self.session_metadata[session_id]['last_updated'] = datetime.now().isoformat()
        
        if self.persist_dir:
            self.save_history()
    
    def get_context(self, session_id: str = "default", num_turns: int = 3, max_tokens: int = 2000) -> str:
        """Get recent conversation context as formatted string with token limit"""
        recent = list(self.sessions.get(session_id, self.history))[-num_turns:]
        
        if not recent:
            return ""
        
        context_parts = []
        for i, turn in enumerate(recent, 1):
            context_parts.append(f"[Turn {i}]")
            context_parts.append(f"User: {turn['query']}")
            answer_preview = turn['answer'][:200] + "..." if len(turn['answer']) > 200 else turn['answer']
            context_parts.append(f"Assistant: {answer_preview}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def get_recent_turns(self, num_turns: int = 5) -> List[Dict]:
        """Get recent turns as list of dicts"""
        return list(self.history)[-num_turns:]
    
    def get_all_queries(self) -> List[str]:
        """Get all queries from history"""
        return [turn['query'] for turn in self.history]
    
    def clear(self):
        """Clear conversation history"""
        self.history.clear()
        self.start_time = datetime.now()
        self.session_id = self._generate_session_id()
    
    def save_history(self, path: Optional[str] = None):
        """Save history to file"""
        if not self.persist_dir and not path:
            return
            
        save_path = path or f"{self.persist_dir}/{self.session_id}.json"
        
        data = {
            'session_id': self.session_id,
            'start_time': self.start_time.isoformat(),
            'history': list(self.history),
            'metadata': self.metadata
        }
        
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_history(self, path: str):
        """Load history from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.session_id = data['session_id']
        self.start_time = datetime.fromisoformat(data['start_time'])
        self.history = deque(data['history'], maxlen=self.max_turns)
        self.metadata = data.get('metadata', {})


# Alias for compatibility with API
HistoryModule = ConversationHistory
