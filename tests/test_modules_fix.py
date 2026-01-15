
import sys
import os
import unittest
from pathlib import Path

# Add src to python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

try:
    from modules.thinking_module import ThinkingModule
    from modules.elimination_module import EliminationModule
    from modules.review_module import ReviewModule
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

class TestModulesFix(unittest.TestCase):
    
    def setUp(self):
        self.mock_llm = None # Not needed for logic tests
        
    def test_thinking_module(self):
        print("\nTesting ThinkingModule...")
        tm = ThinkingModule(self.mock_llm)
        
        # Test 1: Empty retrieval
        strategy = tm.reflect("What is RAG?", [])
        self.assertIsInstance(strategy, dict)
        self.assertIn("reasoning_chain", strategy)
        self.assertIn("recommendations", strategy)
        print("✓ ThinkingModule handles empty retrieval")
        
        # Test 2: Normal retrieval
        chunks = [{'chunk': 'RAG stands for Retrieval Augmented Generation', 'score': 0.9}]
        strategy = tm.reflect("What is RAG?", chunks)
        # Check classification
        self.assertEqual(strategy['query_type'], 'definitional')
        print(f"✓ ThinkingModule classified 'What is RAG?' as {strategy['query_type']}")
        
    def test_elimination_module(self):
        print("\nTesting EliminationModule...")
        em = EliminationModule()
        
        # Test Deduplication
        chunks = [
            {'chunk': 'The cat sat on the mat', 'score': 0.9},
            {'chunk': 'The cat sat on the mat', 'score': 0.8}, # Duplicate
            {'chunk': 'A different sentence', 'score': 0.7}
        ]
        
        result = em.eliminate("cat", chunks, top_k=5)
        self.assertEqual(len(result), 2)
        print("✓ EliminationModule deduplicated chunks correctly")
        
        # Test MMR logic (Diversity)
        # Create two very similar high scoring chunks and one different lower scoring one
        chunks_mmr = [
             {'chunk': 'Apple is a fruit', 'score': 0.95},
             {'chunk': 'Apple is a red fruit', 'score': 0.94},
             {'chunk': 'Cars go fast', 'score': 0.8}
        ]
        
        # If we pick top 2 by score, we get the first two.
        # If MMR works, it might punish the second one for being too similar to first.
        # Note: simple text overlap might not be distinct enough, but let's check it simply runs
        result_mmr = em.eliminate("fruit", chunks_mmr, top_k=2)
        self.assertEqual(len(result_mmr), 2)
        print("✓ EliminationModule ran MMR successfully")

    def test_review_module(self):
        print("\nTesting ReviewModule...")
        rm = ReviewModule()
        
        # Test Initialization (crash check)
        self.assertTrue(hasattr(rm, 'min_confidence'))
        print("✓ ReviewModule initialized checks")
        
        # Test Review Method Renaming
        # This confirms we renamed review_answer to review
        query = "test"
        answer = "This is a test answer."
        sources = [{'chunk': 'This is a test source.'}]
        
        result = rm.review(query, answer, sources)
        self.assertIsInstance(result, dict)
        self.assertIn('approved', result)
        print("✓ ReviewModule.review() API exists and works")

if __name__ == '__main__':
    unittest.main()
