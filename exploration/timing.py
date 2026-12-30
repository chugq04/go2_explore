"""Bounded lightweight wall-time metrics for performance diagnostics."""
from functools import wraps
import time
import numpy as np


def measured(name):
    def decorate(function):
        @wraps(function)
        def call(self,*args,**kwargs):
            t=time.perf_counter()
            try:return function(self,*args,**kwargs)
            finally:
                history=self.performance.setdefault(name,[])
                history.append(time.perf_counter()-t)
                if len(history)>200:del history[:-200]
        return call
    return decorate


def summary(metrics):
    return {name:dict(samples=len(values),median_ms=float(np.median(values)*1000),
                      p95_ms=float(np.percentile(values,95)*1000),max_ms=float(max(values)*1000))
            for name,values in metrics.items() if values}
