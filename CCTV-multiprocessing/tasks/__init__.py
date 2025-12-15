"""Tasks 모듈 - Ray Remote Functions"""
from tasks.fast_inference import fast_inference
from tasks.batch_inference import batch_inference
from tasks.utility import utility

__all__ = ['fast_inference', 'batch_inference', 'utility']


