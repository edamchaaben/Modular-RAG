"""Thinking/Reflection module for enhanced reasoning before answer generation"""

from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class ThinkingModule:
    """Reflection and planning with enhanced reasoning strategies"""
    
    def __init__(self, llm):
        """
        Initialize thinking module
        
        Args:
            llm: Answer generator instance
        """
        self.llm = llm
        
        # Enhanced query type patterns
        self.query_patterns = {
            'factual': ['what', 'who', 'when', 'where', 'which', 'list', 'name'],
            'analytical': ['why', 'how', 'explain', 'analyze', 'discuss', 'elaborate'],
            'comparison': ['compare', 'difference', 'versus', 'vs', 'better', 'pros', 'cons'],
            'opinion': ['should', 'recommend', 'suggest', 'think', 'believe', 'opinion'],
            'procedural': ['steps', 'process', 'procedure', 'how to', 'method', 'guide'],
            'definitional': ['define', 'meaning', 'what is', 'concept'],
            'causal': ['cause', 'effect', 'result', 'consequence', 'lead to'],
        }
        
        # Reasoning strategies
        self.strategies = {
            'factual': 'direct_retrieval',
            'analytical': 'multi_source_synthesis',
            'comparison': 'side_by_side_analysis',
            'opinion': 'evidence_based_reasoning',
            'procedural': 'step_by_step_explanation',
            'definitional': 'conceptual_framework',
            'causal': 'chain_reasoning'
        }
    
    def reflect(
        self,
        query: str,
        retrieved_chunks: List[Dict]
    ) -> Dict:
        """
        Analyze query and plan answer strategy with reasoning
        
        Args:
            query: User query
            retrieved_chunks: Retrieved context chunks
            
        Returns:
            Strategy dictionary with analysis and plan
        """
        # Step 1: Query classification with confidence
        query_type, confidence = self._classify_query(query)
        
        # Step 2: Assess relevance of retrieved chunks
        relevance_scores = self._assess_relevance(query, retrieved_chunks)
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
        
        # Step 3: Determine reasoning strategy
        strategy_name = self.strategies.get(query_type, 'general_synthesis')
        
        # Step 4: Assess coverage and complexity
        needs_multiple = len(retrieved_chunks) > 1 and query_type in ['comparison', 'analytical', 'causal']
        complexity_level = self._assess_complexity(query, query_type)
        
        # Step 5: Generate reasoning chain
        reasoning_chain = self._generate_reasoning_chain(query, retrieved_chunks, query_type)
        
        # Step 6: Generate recommendations
        recommendations = self._generate_recommendations(query_type, avg_relevance)

        return {
            'query_type': query_type,
            'type_confidence': confidence,
            'strategy': strategy_name,
            'avg_relevance': avg_relevance,
            'num_sources_needed': 3 if needs_multiple else 1,
            'complexity_level': complexity_level,
            'recommended_reasoning': self._get_reasoning_prompt(query_type, strategy_name),
            'reasoning_chain': reasoning_chain,
            'recommendations': recommendations,
            'needs_multiple_sources': needs_multiple,
            'num_sources': len(retrieved_chunks),
            'quality_checks': [
                'verify_factual_accuracy',
                'check_consistency_across_sources',
                'ensure_completeness'
            ]
        }
    
    def _classify_query(self, query: str) -> Tuple[str, float]:
        """Classify query type with confidence score"""
        query_lower = query.lower()
        scores = {}
        
        for qtype, keywords in self.query_patterns.items():
            score = sum(query_lower.count(keyword) for keyword in keywords)
            scores[qtype] = score
        
        if not scores or max(scores.values()) == 0:
            return 'general', 0.5
        
        best_type = max(scores, key=scores.get)
        confidence = min(1.0, scores[best_type] / 3.0)  # Normalize confidence
        
        return best_type, confidence
    
    def _assess_relevance(self, query: str, chunks: List[Dict]) -> List[float]:
        """Assess relevance of each chunk to query"""
        if not chunks:
            return []
            
        query_words = set(query.lower().split())
        relevance_scores = []
        
        for chunk in chunks:
            chunk_text = chunk.get('chunk', '').lower()
            chunk_words = set(chunk_text.split())
            
            overlap = len(query_words & chunk_words)
            relevance = overlap / len(query_words) if query_words else 0.5
            
            # Boost by existing score if available
            existing_score = chunk.get('score', 0.5)
            # Weighted average: 60% text overlap, 40% retrieval score
            final_relevance = (relevance * 0.6 + existing_score * 0.4)
            
            relevance_scores.append(final_relevance)
        
        return relevance_scores
    
    def _assess_complexity(self, query: str, query_type: str) -> str:
        """Assess complexity level of the query"""
        # Based on query length and type
        query_length = len(query.split())
        
        if query_type in ['comparison', 'analytical', 'causal']:
            if query_length > 15:
                return 'high'
            return 'medium'
        elif query_type in ['procedural']:
            return 'medium'
        else:
            return 'low' if query_length < 10 else 'medium'
    
    def _get_reasoning_prompt(self, query_type: str, strategy: str) -> str:
        """Get reasoning prompt based on query type"""
        prompts = {
            'factual': 'Extract key facts from sources and synthesize a direct answer.',
            'analytical': 'Analyze the sources thoroughly to explain the concept.',
            'comparison': 'Compare and contrast the elements mentioned in the query.',
            'opinion': 'Provide a reasoned opinion backed by evidence from sources.',
            'procedural': 'Outline the steps clearly and in logical order.',
            'definitional': 'Provide a comprehensive definition with context.',
            'causal': 'Trace the cause-and-effect relationships mentioned.'
        }
        return prompts.get(query_type, 'Provide a comprehensive answer using the available sources.')

    def _generate_reasoning_chain(
        self,
        query: str,
        chunks: List[Dict],
        query_type: str
    ) -> str:
        """Generate step-by-step reasoning plan"""
        steps = []
        
        if query_type == 'factual':
            steps.append("1. Identify the specific fact requested")
            steps.append("2. Locate the fact in the sources")
            steps.append("3. Verify consistency across sources")
            steps.append("4. Present the fact clearly and cite source")
        
        elif query_type == 'analytical':
            steps.append("1. Understand the phenomenon to analyze")
            steps.append("2. Gather relevant information from sources")
            steps.append("3. Identify causes, effects, or mechanisms")
            steps.append("4. Construct a logical explanation")
            steps.append("5. Support with evidence from sources")
        
        elif query_type == 'comparison':
            steps.append("1. Identify items/concepts to compare")
            steps.append("2. Find information about each in sources")
            steps.append("3. Determine comparison criteria")
            steps.append("4. Highlight similarities and differences")
            steps.append("5. Draw conclusions based on comparison")
        
        elif query_type == 'procedural':
            steps.append("1. Identify the process/procedure requested")
            steps.append("2. Extract sequential steps from sources")
            steps.append("3. Order steps logically")
            steps.append("4. Include necessary details and warnings")
        
        else:  # general
            steps.append("1. Understand the query intent")
            steps.append("2. Extract relevant information from sources")
            steps.append("3. Synthesize information coherently")
            steps.append("4. Provide a clear, accurate answer")
        
        return "\n".join(steps)
    
    def _generate_recommendations(
        self,
        query_type: str,
        confidence: float
    ) -> List[str]:
        """Generate recommendations for answer generation"""
        recommendations = []
        
        if confidence < 0.3:
            recommendations.append("Low relevance: Consider indicating uncertainty")
            recommendations.append("May need to retrieve more sources")
        
        if query_type == 'comparison':
            recommendations.append("Use structured format (bullet points or table)")
            recommendations.append("Explicitly label items being compared")
        
        if query_type == 'analytical':
            recommendations.append("Provide step-by-step reasoning")
            recommendations.append("Support claims with evidence")
        
        if query_type == 'factual':
            recommendations.append("Be concise and direct")
            recommendations.append("Cite specific source")
        
        return recommendations
    
    def think_aloud(self, strategy: Dict) -> str:
        """
        Generate a "thinking aloud" explanation of the strategy
        
        Args:
            strategy: Strategy dictionary from reflect()
            
        Returns:
            Human-readable explanation
        """
        lines = []
        lines.append(f"🤔 **Thinking Process:**")
        lines.append(f"- Query Type: {strategy.get('query_type', 'unknown').capitalize()}")
        lines.append(f"- Confidence: {strategy.get('type_confidence', 0):.1%}")
        lines.append(f"- Sources Retrieved: {strategy.get('num_sources', 0)}")
        
        if strategy.get('needs_multiple_sources'):
            lines.append("- Multiple sources needed for comprehensive answer")
        
        lines.append(f"\n**Reasoning Plan:**")
        lines.append(strategy.get('reasoning_chain', 'No plan generated.'))
        
        if strategy.get('recommendations'):
            lines.append(f"\n**Recommendations:**")
            for rec in strategy['recommendations']:
                lines.append(f"- {rec}")
        
        return "\n".join(lines)
