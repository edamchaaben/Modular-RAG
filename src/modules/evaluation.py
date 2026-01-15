"""Evaluation module for RAG system with LLM-as-Judge and automated metrics"""

from typing import Dict, List, Optional
import json
import logging

logger = logging.getLogger(__name__)

class RAGEvaluator:
    """Comprehensive RAG system evaluation"""
    
    def __init__(self, judge_llm=None, enable_caching=True):
        """
        Initialize evaluator
        
        Args:
            judge_llm: LLM instance for judge evaluations (optional)
            enable_caching: Cache judge evaluations to avoid redundant LLM calls
        """
        self.judge_llm = judge_llm
        self.enable_caching = enable_caching
        self._judge_cache = {} if enable_caching else None
        
        # Initialize metric scorers (lazy load)
        self.rouge_scorer = None
        self.bleu_scorer = None
    
    def _load_rouge(self):
        """Lazy load ROUGE scorer"""
        if self.rouge_scorer is None:
            try:
                from rouge_score import rouge_scorer
                self.rouge_scorer = rouge_scorer.RougeScorer(
                    ['rouge1', 'rouge2', 'rougeL'],
                    use_stemmer=True
                )
            except ImportError:
                print("Warning: rouge-score not installed")
    
    def _load_bleu(self):
        """Lazy load BLEU scorer"""
        if self.bleu_scorer is None:
            try:
                from sacrebleu.metrics import BLEU
                self.bleu_scorer = BLEU()
            except ImportError:
                print("Warning: sacrebleu not installed")
    
    def evaluate_answer(
        self,
        query: str,
        answer: str,
        ground_truth: Optional[str] = None,
        sources: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Comprehensive answer evaluation
        
        Args:
            query: User query
            answer: Generated answer
            ground_truth: Reference answer (if available)
            sources: Source documents used
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        # Automated reference-based metrics (if ground truth available)
        if ground_truth:
            metrics['rouge'] = self._compute_rouge(answer, ground_truth)
            metrics['bleu'] = self._compute_bleu(answer, ground_truth)
        
        # LLM-as-Judge evaluation (always provide, fallback to heuristic if needed)
        judge_scores = {}  # Initialize as empty dict
        try:
            if self.judge_llm:
                judge_scores = self._llm_judge(query, answer, sources)
                # Fallback to heuristic scoring if judge fails
                if 'error' in judge_scores:
                    logger.warning(f"Judge failed, using heuristic: {judge_scores.get('error')}")
                    judge_scores = self._heuristic_judge(query, answer, sources)
            else:
                logger.info("No judge LLM available, using heuristic scoring")
                judge_scores = self._heuristic_judge(query, answer, sources)
        except Exception as e:
            logger.error(f"Judge evaluation exception: {e}", exc_info=True)
            # Fallback to heuristic on any exception
            judge_scores = self._heuristic_judge(query, answer, sources)
        
        # Ensure judge_scores is never empty
        if not judge_scores:
            logger.warning("Judge scores empty, using fallback heuristic")
            judge_scores = self._heuristic_judge(query, answer, sources)
        
        metrics['judge'] = judge_scores
        
        # Reference-free metrics
        metrics['answer_length'] = len(answer.split())
        metrics['num_sources_used'] = len(sources) if sources else 0
        
        if sources:
            metrics['avg_source_score'] = sum(s.get('score', 0) for s in sources) / len(sources)
        
        # Compute overall score
        metrics['overall_score'] = self._compute_overall_score(metrics)
        
        return metrics
    
    def _compute_rouge(self, answer: str, reference: str) -> Dict:
        """
        Compute ROUGE scores
        
        Args:
            answer: Generated answer
            reference: Reference answer
            
        Returns:
            ROUGE scores
        """
        self._load_rouge()
        
        if self.rouge_scorer is None:
            return {}
        
        scores = self.rouge_scorer.score(reference, answer)
        
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    def _compute_bleu(self, answer: str, reference: str) -> float:
        """
        Compute BLEU score
        
        Args:
            answer: Generated answer
            reference: Reference answer
            
        Returns:
            BLEU score
        """
        self._load_bleu()
        
        if self.bleu_scorer is None:
            return 0.0
        
        score = self.bleu_scorer.sentence_score(answer, [reference])
        return score.score / 100.0  # Normalize to 0-1
    
    def _llm_judge(
        self,
        query: str,
        answer: str,
        sources: Optional[List[Dict]]
    ) -> Dict:
        """
        Use LLM to judge answer quality with caching support
        
        Args:
            query: User query
            answer: Generated answer
            sources: Source documents
            
        Returns:
            Judge scores and feedback
        """
        if not self.judge_llm:
            return {}
        
        # Check cache first
        cache_key = f"{hash(query)}_{hash(answer)}"
        if self.enable_caching and cache_key in self._judge_cache:
            logger.info("Using cached judge evaluation")
            return self._judge_cache[cache_key]
        
        source_text = ""
        if sources:
            source_text = "\n".join([
                f"Source {i+1}: {s.get('chunk', '')[:200]}..."
                for i, s in enumerate(sources[:3])
            ])
        
        prompt = f"""Evaluate this answer on a scale of 1-10 for each criterion:

Query: {query}

Answer: {answer}

Sources Used:
{source_text}

Evaluation Criteria:
1. Relevance - Does it directly answer the query?
2. Accuracy - Is it factually correct based on sources?
3. Completeness - Does it cover all important aspects?
4. Clarity - Is it well-written, clear, and coherent?

Respond ONLY with a valid JSON object in this exact format:
{{
    "relevance": <score 1-10>,
    "accuracy": <score 1-10>,
    "completeness": <score 1-10>,
    "clarity": <score 1-10>,
    "overall": <average score>,
    "justification": "<brief explanation in one sentence>"
}}"""
        
        try:
            response = self.judge_llm.generate_simple(prompt)
            
            if not response:
                logger.warning("Judge LLM returned empty response")
                return {'error': 'Empty judge response'}
            
            # Extract JSON from response
            start = response.find('{')
            end = response.rfind('}') + 1
            
            if start != -1 and end > start:
                json_str = response[start:end]
                try:
                    scores = json.loads(json_str)
                    
                    # Normalize scores to 0-1
                    for key in ['relevance', 'accuracy', 'completeness', 'clarity', 'overall']:
                        if key in scores and isinstance(scores[key], (int, float)):
                            scores[key] = min(1.0, max(0.0, scores[key] / 10.0))
                    
                    # Cache result if caching enabled
                    if self.enable_caching:
                        self._judge_cache[cache_key] = scores
                    
                    return scores
                    
                except json.JSONDecodeError as je:
                    logger.error(f"JSON decode error: {je}")
                    return {'error': 'Failed to parse judge JSON'}
            else:
                logger.warning("Could not find JSON in judge response")
                return {'error': 'No JSON found in judge response'}
                
        except Exception as e:
            logger.error(f"Judge evaluation failed: {str(e)}")
            return {'error': f'Judge evaluation error: {str(e)[:100]}'}
    
    def _heuristic_judge(
        self,
        query: str,
        answer: str,
        sources: Optional[List[Dict]]
    ) -> Dict:
        """
        Fallback heuristic scoring when LLM judge fails
        
        Args:
            query: User query
            answer: Generated answer
            sources: Source documents
            
        Returns:
            Heuristic judge scores
        """
        # Compute simple heuristics
        answer_len = len(answer.split())
        query_len = len(query.split())
        
        # Relevance: check if query terms appear in answer (0-1)
        query_words = set(query.lower().split())
        answer_words = set(answer.lower().split())
        relevance = len(query_words & answer_words) / max(len(query_words), 1) if query_words else 0.5
        
        # Completeness: longer answers tend to be more complete
        completeness = min(1.0, answer_len / (query_len * 3)) if query_len > 0 else 0.5
        
        # Clarity: simpler sentences (fewer long words) = clearer
        long_words = sum(1 for w in answer.split() if len(w) > 12)
        clarity = max(0.0, 1.0 - (long_words / max(answer_len, 1) * 0.5))
        
        # Accuracy: based on source quality
        accuracy = 0.7
        if sources:
            avg_source_score = sum(s.get('score', 0.5) for s in sources) / len(sources)
            accuracy = min(1.0, avg_source_score * 1.2)
        
        overall = (relevance + accuracy + completeness + clarity) / 4.0
        
        return {
            'relevance': relevance,
            'accuracy': accuracy,
            'completeness': completeness,
            'clarity': clarity,
            'overall': overall,
            'justification': 'Computed using heuristic scoring (LLM judge unavailable)'
        }
    
    def _compute_overall_score(self, metrics: Dict) -> float:
        """
        Compute overall score from all metrics with weighted averaging
        
        Args:
            metrics: Dictionary of metrics
            
        Returns:
            Overall score (0-1)
        """
        weighted_scores = []
        total_weight = 0
        
        # ROUGE scores (weight: 0.3)
        if 'rouge' in metrics and metrics['rouge']:
            rouge_avg = (
                metrics['rouge'].get('rouge1', 0) +
                metrics['rouge'].get('rouge2', 0) +
                metrics['rouge'].get('rougeL', 0)
            ) / 3
            weight = 0.3
            weighted_scores.append(rouge_avg * weight)
            total_weight += weight
        
        # BLEU score (weight: 0.2)
        if 'bleu' in metrics and metrics['bleu']:
            weight = 0.2
            weighted_scores.append(metrics['bleu'] * weight)
            total_weight += weight
        
        # Judge overall score (weight: 0.4)
        if 'judge' in metrics and 'overall' in metrics['judge']:
            judge_score = metrics['judge'].get('overall', 0)
            if not isinstance(judge_score, str):  # Ignore error strings
                weight = 0.4
                weighted_scores.append(judge_score * weight)
                total_weight += weight
        
        # Source score (weight: 0.1)
        if 'avg_source_score' in metrics:
            weight = 0.1
            weighted_scores.append(metrics['avg_source_score'] * weight)
            total_weight += weight
        
        if total_weight > 0:
            return min(1.0, sum(weighted_scores) / total_weight)
        return 0.5
    
    def benchmark(
        self,
        test_set: List[Dict],
        rag_pipeline_func
    ) -> Dict:
        """
        Run full benchmark on test set
        
        Args:
            test_set: List of test items with 'query' and 'reference' fields
            rag_pipeline_func: Function that takes query and returns answer + sources
            
        Returns:
            Aggregated benchmark results
        """
        results = []
        
        for item in test_set:
            query = item['query']
            reference = item.get('reference')
            
            # Run RAG pipeline
            try:
                answer, sources = rag_pipeline_func(query)
                
                # Evaluate
                eval_result = self.evaluate_answer(
                    query=query,
                    answer=answer,
                    ground_truth=reference,
                    sources=sources
                )
                
                results.append({
                    'query': query,
                    'answer': answer,
                    'evaluation': eval_result
                })
                
            except Exception as e:
                results.append({
                    'query': query,
                    'error': str(e)
                })
        
        # Aggregate results
        return self._aggregate_results(results)
    
    def _aggregate_results(self, results: List[Dict]) -> Dict:
        """
        Aggregate benchmark results
        
        Args:
            results: List of individual results
            
        Returns:
            Aggregated statistics
        """
        successful = [r for r in results if 'evaluation' in r]
        
        if not successful:
            return {'num_queries': len(results), 'success_rate': 0}
        
        # Aggregate metrics
        aggregated = {
            'num_queries': len(results),
            'num_successful': len(successful),
            'success_rate': len(successful) / len(results),
            'avg_overall_score': 0,
            'avg_answer_length': 0
        }
        
        # Compute averages
        total_overall = 0
        total_length = 0
        
        for result in successful:
            eval_metrics = result['evaluation']
            total_overall += eval_metrics.get('overall_score', 0)
            total_length += eval_metrics.get('answer_length', 0)
        
        aggregated['avg_overall_score'] = total_overall / len(successful)
        aggregated['avg_answer_length'] = total_length / len(successful)
        
        # Judge metrics if available
        judge_results = [r['evaluation'].get('judge', {}) for r in successful 
                        if 'judge' in r['evaluation']]
        
        if judge_results:
            aggregated['judge'] = {
                'avg_relevance': sum(j.get('relevance', 0) for j in judge_results) / len(judge_results),
                'avg_accuracy': sum(j.get('accuracy', 0) for j in judge_results) / len(judge_results),
                'avg_completeness': sum(j.get('completeness', 0) for j in judge_results) / len(judge_results),
                'avg_clarity': sum(j.get('clarity', 0) for j in judge_results) / len(judge_results)
            }
        
        return aggregated
    
    def create_evaluation_report(self, metrics: Dict) -> str:
        """
        Create human-readable evaluation report
        
        Args:
            metrics: Evaluation metrics
            
        Returns:
            Formatted report string
        """
        lines = ["📊 **Evaluation Report**\n"]
        
        # Overall score
        overall = metrics.get('overall_score', 0)
        lines.append(f"**Overall Score**: {overall:.1%} {'✅' if overall > 0.7 else '⚠️' if overall > 0.5 else '❌'}\n")
        
        # Judge scores
        if 'judge' in metrics and 'overall' in metrics['judge']:
            judge = metrics['judge']
            lines.append("**LLM Judge Scores:**")
            lines.append(f"- Relevance: {judge.get('relevance', 0):.1%}")
            lines.append(f"- Accuracy: {judge.get('accuracy', 0):.1%}")
            lines.append(f"- Completeness: {judge.get('completeness', 0):.1%}")
            lines.append(f"- Clarity: {judge.get('clarity', 0):.1%}")
            
            if 'justification' in judge:
                lines.append(f"\n*{judge['justification']}*\n")
        
        # ROUGE scores
        if 'rouge' in metrics and metrics['rouge']:
            rouge = metrics['rouge']
            lines.append("**ROUGE Scores:**")
            lines.append(f"- ROUGE-1: {rouge.get('rouge1', 0):.1%}")
            lines.append(f"- ROUGE-2: {rouge.get('rouge2', 0):.1%}")
            lines.append(f"- ROUGE-L: {rouge.get('rougeL', 0):.1%}\n")
        
        # Other metrics
        lines.append("**Other Metrics:**")
        lines.append(f"- Answer Length: {metrics.get('answer_length', 0)} words")
        lines.append(f"- Sources Used: {metrics.get('num_sources_used', 0)}")
        
        if 'avg_source_score' in metrics:
            lines.append(f"- Avg Source Relevance: {metrics['avg_source_score']:.1%}")
        
        return "\n".join(lines)
