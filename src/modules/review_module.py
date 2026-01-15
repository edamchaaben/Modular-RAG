"""Review/validation module for checking answer quality"""

from typing import Dict, List, Optional
import re
import logging

logger = logging.getLogger(__name__)

class ReviewModule:
    """Review and validate generated answers with adaptive thresholds"""
    
    def __init__(self, llm=None, strict_mode: bool = False):
        """
        Initialize review module
        
        Args:
            llm: Answer generator instance (optional, for LLM-based checks)
            strict_mode: If True, reject answers more aggressively
        """
        self.llm = llm
        self.strict_mode = strict_mode
        
        # Adaptive threshold settings
        self.base_confidence = 0.6 if strict_mode else 0.4
        self.base_grounding = 0.7 if strict_mode else 0.5
        
        # Required attributes (fixing crash)
        self.min_confidence = 0.5
        self.min_grounding = 0.4
        
        # Track historical accuracy for adaptive adjustment
        self.validation_history = []
        self.accuracy_rate = 0.5
    
    def review(
        self,
        query: str,
        answer: str,
        sources: List[Dict],
        query_confidence: Optional[float] = None
    ) -> Dict:
        """
        Review answer quality and accuracy with adaptive thresholds
        
        Args:
            query: Original query
            answer: Generated answer
            sources: Source documents used
            query_confidence: Optional confidence estimate for query
            
        Returns:
            Review result dictionary with adaptive scoring
        """
        # Adjust thresholds based on query type and historical performance
        adaptive_confidence = self._compute_adaptive_threshold(query, query_confidence)
        adaptive_grounding = self._compute_adaptive_grounding(sources)
        
        checks = {
            'is_grounded': self._check_grounding(answer, sources, adaptive_grounding),
            'is_complete': self._check_completeness(query, answer),
            'has_hallucination': self._detect_hallucination(answer, sources),
            'confidence_score': self._estimate_confidence(answer, sources, adaptive_confidence),
            'length_appropriate': self._check_length(answer, query),
            'has_hedging': self._detect_hedging(answer),
            'adaptive_thresholds': {
                'confidence': adaptive_confidence,
                'grounding': adaptive_grounding
            }
        }
        
        # Determine if answer should be approved
        approved = all([
            checks['confidence_score'] >= self.min_confidence,
            not checks['has_hallucination'],
            checks['is_complete'],
            checks['length_appropriate']
        ])
        
        # Generate feedback
        feedback = self._generate_feedback(checks)
        
        result = {
            'approved': approved,
            'answer': answer,
            'checks': checks,
            'feedback': feedback,
            'action': 'accept' if approved else 'revise',
            'revised_answer': answer # Default to original if no revision logic
        }
        
        return result
    
    def _compute_adaptive_threshold(self, query: str, query_confidence: Optional[float] = None) -> float:
        """Compute adaptive confidence threshold based on query type"""
        base = self.base_confidence
        
        # Adjust based on query confidence
        if query_confidence is not None:
            base = base * (0.8 + query_confidence * 0.4)
        
        # Adjust based on historical accuracy
        base = base * (0.5 + self.accuracy_rate * 0.5)
        
        return min(1.0, max(0.2, base))
    
    def _compute_adaptive_grounding(self, sources: List[Dict]) -> float:
        """Compute adaptive grounding threshold based on source quality"""
        base = self.base_grounding
        
        if not sources:
            return base
        
        # Adjust based on average source score
        avg_score = sum(s.get('score', 0.5) for s in sources) / len(sources)
        base = base * (0.7 + avg_score * 0.3)
        
        return min(1.0, max(0.3, base))
    
    def _check_grounding(self, answer: str, sources: List[Dict], threshold: Optional[float] = None) -> bool:
        """Check if answer is grounded in sources"""
        if not sources:
            return False
        
        target_threshold = threshold if threshold is not None else self.min_grounding
        
        # Simple check: see if key phrases from answer appear in sources
        answer_sentences = answer.split('.')
        source_text = " ".join([s.get('chunk', '') for s in sources]).lower()
        
        grounded_sentences = 0
        valid_sentences = 0
        
        for sentence in answer_sentences:
            if len(sentence.strip()) > 20:
                valid_sentences += 1
                # Check if major words from sentence appear in sources
                words = [w.lower() for w in sentence.split() if len(w) > 4]
                if words:
                    matches = sum(1 for w in words if w in source_text)
                    if matches / len(words) > 0.5: # internal threshold
                        grounded_sentences += 1
        
        if valid_sentences == 0:
            return True # Too short to check
            
        return (grounded_sentences / valid_sentences) >= target_threshold
    
    def _check_completeness(self, query: str, answer: str) -> bool:
        """Check if answer addresses the query completely"""
        # Check if answer is not too short
        if len(answer.split()) < 10:
            return False
        
        # Check if answer contains question words from query
        query_words = set(query.lower().split())
        answer_lower = answer.lower()
        
        # Look for key query terms in answer
        important_words = [w for w in query_words if len(w) > 4]
        if important_words:
            coverage = sum(1 for w in important_words if w in answer_lower) / len(important_words)
            return coverage > 0.3
        
        return True
    
    def _detect_hallucination(self, answer: str, sources: List[Dict]) -> bool:
        """Detect potential hallucinations (making up facts not in sources)"""
        # Patterns that might indicate hallucination
        hallucination_patterns = [
            r'according to.*studies',  # Vague citations
            r'\d{4}',  # Specific years 
            r'\d+%',  # Specific percentages
        ]
        
        source_text = " ".join([s.get('chunk', '') for s in sources])
        
        for pattern in hallucination_patterns:
            matches = re.findall(pattern, answer, re.IGNORECASE)
            for match in matches:
                if match not in source_text:
                    # Potential hallucination
                    return True
        
        return False
    
    def _estimate_confidence(self, answer: str, sources: List[Dict], adaptive_threshold: float) -> float:
        """Estimate confidence score for the answer"""
        scores = []
        
        # Score based on source relevance
        if sources:
            avg_source_score = sum(s.get('score', 0.5) for s in sources) / len(sources)
            scores.append(avg_source_score)
        else:
            scores.append(0.0)
        
        # Score based on answer length
        answer_length = len(answer.split())
        if 20 <= answer_length <= 200:
            length_score = 1.0
        elif answer_length < 10:
            length_score = 0.3
        else:
            length_score = 0.7
        scores.append(length_score)
        
        # Score based on hedging
        hedging_score = 0.8 if self._detect_hedging(answer) else 1.0
        scores.append(hedging_score)
        
        final_score = sum(scores) / len(scores) if scores else 0.5
        
        # Adjust by adaptive threshold
        if final_score < adaptive_threshold:
            final_score *= 0.8 # Penalize if below threshold
            
        return final_score
    
    def _check_length(self, answer: str, query: str) -> bool:
        """Check if answer length is appropriate for query"""
        answer_length = len(answer.split())
        
        if answer_length < 5:
            return False  # Too short
        
        if answer_length > 1000:
            return False  # Too long
        
        return True
    
    def _detect_hedging(self, answer: str) -> bool:
        """Detect hedging language"""
        hedging_words = [
            'might', 'could', 'possibly', 'perhaps', 'maybe',
            'appears', 'seems', 'suggests', 'indicates',
            'unclear', 'uncertain'
        ]
        
        answer_lower = answer.lower()
        return any(word in answer_lower for word in hedging_words)
    
    def _generate_feedback(self, checks: Dict) -> List[str]:
        """Generate human-readable feedback from checks"""
        feedback = []
        
        if not checks['is_grounded']:
            feedback.append("⚠️ Answer may not be well-grounded in sources")
        
        if checks['has_hallucination']:
            feedback.append("⚠️ Potential hallucination detected (specific facts not in sources)")
        
        if not checks['is_complete']:
            feedback.append("⚠️ Answer may be incomplete")
        
        if not checks['length_appropriate']:
            feedback.append("⚠️ Answer length is not appropriate")
        
        if checks['confidence_score'] < self.min_confidence:
            feedback.append(f"⚠️ Low confidence ({checks['confidence_score']:.1%})")
        
        if checks['has_hedging']:
            feedback.append("ℹ️ Answer contains hedging language (appropriate for uncertain topics)")
        
        if not feedback:
            feedback.append("✅ Answer passed all quality checks")
        
        return feedback
    
    def suggest_improvements(self, review_result: Dict) -> List[str]:
        """Suggest improvements based on review results"""
        suggestions = []
        checks = review_result['checks']
        
        if not checks['is_grounded']:
            suggestions.append("Add more direct quotes or citations from sources")
        
        if checks['has_hallucination']:
            suggestions.append("Remove specific facts that don't appear in sources")
            suggestions.append("Stick to information explicitly stated in sources")
        
        if not checks['is_complete']:
            suggestions.append("Address all aspects of the query")
            suggestions.append("Expand answer with more details from sources")
        
        if checks['confidence_score'] < 0.5:
            suggestions.append("Consider retrieving more relevant sources")
            suggestions.append("Indicate uncertainty where appropriate")
        
        return suggestions
