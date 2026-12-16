#!/usr/bin/env python3
"""Two-Layer Weight & Runtime Fidelity Evaluation Suite for Model2Metal v2 (`D-20261216-03` §4 P1-2).

Evaluates and emits shared `quant_quality` cards (`variants` + `runtime_modifiers`) into
`models/<category>/<slug>/meta.yaml`:
- Layer 1 (`variants`):
  - LLM / VLM: Frozen WikiText-2 + Multi-Language Code teacher-forcing perplexity (`ppl_wiki`,
    `ppl_code`) and forward KL divergence (`kld_wiki`, `kld_code`) against the highest-precision
    reference checkpoint available, frozen executable HumanEval-16 & GSM8K-20 capability probe
    retention (`humaneval_pass_pct`, `humaneval_retention_pct`, `gsm8k_pass_pct`,
    `gsm8k_retention_pct`), and 20-prompt long-generation repetition loop rate (`ngram_loop_rate`).
  - Image / Video: Fixed 3-prompt `seed=42` structural similarity (`ssim`, Wang et al. 2004
    11x11 Gaussian window) and perceptual distance (`lpips`, Zhang et al. 2018 AlexNet LPIPS)
    against high-precision BF16 reference renders.
- Layer 2 (`runtime_modifiers`):
  - `<16-bit` lossy KV caches (`nvfp4`, `tq4` + `omlx_m1_tq_fix`, `q4_0` / `q8_0` / `int8` KV) and
    weight surgeries (`bf16_to_fp16` cast, `adaln` rank-8 fold, `wan22_mlx` pre-quantization
    Dual-LoRA fusion), recording `logit_kld_delta` and 16K/32K 3-Needle retrieval
    (`needle_16k_pct`, `needle_32k_pct`) with `match` token lists for `resolve_profile_quant_quality`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.certify import (  # noqa: E402
    _HOST_PATH_LEAK_RE,
    _check_quant_quality_floors,
    _profile_uses_lossy_kv_or_surgery,
)
from model2metal.registry import load_registry, resolve_profile_quant_quality  # noqa: E402
from model2metal.schema import (  # noqa: E402
    FORBIDDEN_INTERNAL_TERMS,
    VALID_PRECISION_TIERS,
    infer_precision_tier,
    validate_meta,
)

# ---------------------------------------------------------------------------
# Path & Privacy Sanitization
# ---------------------------------------------------------------------------

_USER_PATH_SUB_RE = re.compile(r"/(?:private/)?(?:Users|home)/[A-Za-z0-9._-]+")
_PRIVATE_HOST_RE = re.compile(
    r"\b(?:mac-studio\.local(?:-[0-9a-f]+)?|Mac-Studio\.local|Mac-mini\.local"
    r"|studio13deMac-Studio|studio15deMac-Studio|M6-16G-G01|tenant|chuzu|zbw)\b",
    re.I,
)
_LAN_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


def sanitize_text(text: str) -> str:
    """Strip host home paths, internal usernames/hostnames, and private LAN IPs."""
    if not text:
        return text
    cleaned = _USER_PATH_SUB_RE.sub("<M2M_WORK>", str(text))
    cleaned = _PRIVATE_HOST_RE.sub("<M2M_HOST>", cleaned)
    cleaned = _LAN_IP_RE.sub("<M2M_LAN_IP>", cleaned)
    return cleaned


def sanitize_telemetry_obj(obj: Any) -> Any:
    """Recursively sanitize all strings & dict keys inside a results structure."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_telemetry_obj(x) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_telemetry_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {sanitize_text(str(k)): sanitize_telemetry_obj(v) for k, v in obj.items()}
    return obj


def assert_clean_public_payload(obj: Any, label: str = "payload") -> None:
    """Hard gate ensuring zero host path leaks or forbidden internal identifiers."""
    dumped = json.dumps(obj, ensure_ascii=False)
    m = _HOST_PATH_LEAK_RE.search(dumped)
    if m:
        raise ValueError(f"{label}: unsanitized host path detected: '{m.group(0)}'")
    low = dumped.lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term.lower() in low:
            raise ValueError(f"{label}: forbidden internal identifier '{term}' detected")


# ---------------------------------------------------------------------------
# Frozen Canonical Evaluation Corpora & Probes (WikiText-2, Code, HumanEval, GSM8K, Loop, 3-Needle, Media)
# ---------------------------------------------------------------------------

FROZEN_WIKI_CORPUS = textwrap.dedent(
    """\
    = Architecture of Unified Memory Processors =

    In modern system-on-chip designs, unified memory architecture integrates high-bandwidth low-power dynamic random-access memory directly onto the processor interposer package. Unlike discrete graphics cards that transfer tensors across a peripheral component interconnect bus, a unified memory fabric enables central processing cores, graphics execution clusters, neural matrix accelerators, and media decode engines to address identical physical page frames without host-to-device copies. Coherency controllers maintain cache line states across heterogeneous compute domains while memory controllers interleave traffic across sixteen to thirty-two independent channels, achieving sustained bandwidths exceeding eight hundred gigabytes per second on ultra-wide silicon packages.

    = Quantum Harmonic Oscillator and Coherent States =

    In quantum mechanics, the harmonic oscillator describes a particle experiencing a restoring force proportional to its displacement from equilibrium. Solving the time-independent Schrodinger equation yields discrete energy eigenvalues equally spaced by Planck's reduced constant multiplied by the angular frequency, with a non-zero ground-state energy arising directly from canonical commutation relations between position and momentum operators. Ladder operators introduced by Paul Dirac raise and lower eigenstates algebraically without solving differential equations in coordinate space, forming the mathematical foundation for quantized electromagnetic radiation modes in cavity quantum electrodynamics.

    = Cellular Respiration and Oxidative Phosphorylation =

    Eukaryotic cells conserve chemical energy from nutrient oxidation primarily within the inner mitochondrial membrane through oxidative phosphorylation. Reduced nicotinamide adenine dinucleotide and flavin adenine dinucleotide donate electrons to a sequence of multiprotein respiratory complexes that pump protons from the mitochondrial matrix into the intermembrane space. The resulting electrochemical proton gradient drives adenosine triphosphate synthase, a rotary molecular motor whose catalytic beta subunits undergo sequential conformational transitions to phosphorylate adenosine diphosphate at high thermodynamic efficiency.

    = Orbital Mechanics and Hohmann Transfer Trajectories =

    A Hohmann transfer orbit is an elliptical spacecraft trajectory used to transfer between two coplanar circular orbits of different radii around a central gravitating body using two impulsive engine burns. First derived by Walter Hohmann in 1925, the maneuver applies a prograde velocity increment at periapsis to enter the transfer ellipse and a second prograde increment at apoapsis to circularize at the target altitude. Although bi-elliptic transfers can require slightly less propellant for extreme orbital radius ratios exceeding 11.94, the Hohmann transfer minimizes delta-v for most planetary and geostationary mission profiles.
    """
).strip()

FROZEN_CODE_CORPUS = textwrap.dedent(
    """\
    from __future__ import annotations
    from dataclasses import dataclass
    from typing import Generic, Iterable, Optional, TypeVar

    T = TypeVar("T")


    class FenwickTree:
        \"\"\"1-indexed binary indexed tree supporting O(log N) prefix sums and point updates.\"\"\"

        def __init__(self, values: Iterable[float]) -> None:
            arr = [float(v) for v in values]
            self._n = len(arr)
            self._bit = [0.0] * (self._n + 1)
            for idx, val in enumerate(arr, start=1):
                self._bit[idx] += val
                parent = idx + (idx & -idx)
                if parent <= self._n:
                    self._bit[parent] += self._bit[idx]

        def add(self, index: int, delta: float) -> None:
            if not (0 <= index < self._n):
                raise IndexError(f"index {index} out of bounds for size {self._n}")
            pos = index + 1
            while pos <= self._n:
                self._bit[pos] += delta
                pos += pos & -pos

        def prefix_sum(self, count: int) -> float:
            pos = max(0, min(count, self._n))
            total = 0.0
            while pos > 0:
                total += self._bit[pos]
                pos -= pos & -pos
            return total

        def range_sum(self, left: int, right: int) -> float:
            if right <= left:
                return 0.0
            return self.prefix_sum(right) - self.prefix_sum(left)


    // Rust lock-free single-producer single-consumer ring buffer index arithmetic
    pub struct SpscRing<T, const N: usize> {
        slots: [Option<T>; N],
        head: usize,
        tail: usize,
    }

    impl<T, const N: usize> SpscRing<T, N> {
        pub fn capacity(&self) -> usize {
            N.saturating_sub(1)
        }

        pub fn len(&self) -> usize {
            (self.tail + N - self.head) % N
        }

        pub fn push(&mut self, item: T) -> Result<(), T> {
            let next = (self.tail + 1) % N;
            if next == self.head {
                return Err(item);
            }
            self.slots[self.tail] = Some(item);
            self.tail = next;
            Ok(())
        }

        pub fn pop(&mut self) -> Option<T> {
            if self.head == self.tail {
                return None;
            }
            let item = self.slots[self.head].take();
            self.head = (self.head + 1) % N;
            item
        }
    }
    """
).strip()

FROZEN_HUMANEVAL_PROBES: tuple[dict[str, str], ...] = (
    {
        "id": "HE_000_has_close_elements",
        "entry_point": "has_close_elements",
        "prompt": (
            "Write a Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` "
            "that returns True if any two distinct elements in `numbers` are closer to each other than "
            "`threshold` (strictly `< threshold`), and False otherwise. Return ONLY valid Python code."
        ),
        "test": (
            "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) is True\n"
            "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) is False\n"
            "assert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) is True\n"
            "assert has_close_elements([1.0, 2.0, 3.0], 0.5) is False\n"
        ),
    },
    {
        "id": "HE_001_separate_paren_groups",
        "entry_point": "separate_paren_groups",
        "prompt": (
            "Write a Python function `separate_paren_groups(paren_string: str) -> list[str]` that ignores spaces "
            "and splits `paren_string` into separate top-level balanced parenthesis groups. "
            "Example: `'( ) (( )) (( )( ))'` -> `['()', '(())', '(()())']`. Return ONLY valid Python code."
        ),
        "test": (
            "assert separate_paren_groups('(()()) ((())) () ((())()())') == ['(()())', '((()))', '()', '((())()())']\n"
            "assert separate_paren_groups('() (()) ((())) (((())))') == ['()', '(())', '((()))', '(((())))']\n"
        ),
    },
    {
        "id": "HE_003_below_zero",
        "entry_point": "below_zero",
        "prompt": (
            "Write a Python function `below_zero(operations: list[int]) -> bool` starting from balance 0 "
            "that applies each deposit/withdrawal in `operations` and returns True as soon as the balance "
            "falls strictly below 0, otherwise False. Return ONLY valid Python code."
        ),
        "test": (
            "assert below_zero([1, 2, 3]) is False\n"
            "assert below_zero([1, 2, -4, 5]) is True\n"
            "assert below_zero([1, -1, 2, -2, 5, -5, 4, -4]) is False\n"
        ),
    },
    {
        "id": "HE_005_intersperse",
        "entry_point": "intersperse",
        "prompt": (
            "Write a Python function `intersperse(numbers: list[int], delimeter: int) -> list[int]` "
            "that inserts `delimeter` between every two consecutive elements of `numbers`. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "assert intersperse([], 7) == []\n"
            "assert intersperse([5, 6, 3, 2], 8) == [5, 8, 6, 8, 3, 8, 2]\n"
            "assert intersperse([2, 2, 2], 2) == [2, 2, 2, 2, 2]\n"
        ),
    },
    {
        "id": "HE_006_parse_nested_parens",
        "entry_point": "parse_nested_parens",
        "prompt": (
            "Write a Python function `parse_nested_parens(paren_string: str) -> list[int]` taking space-separated "
            "groups of parentheses and returning the maximum nesting depth for each non-empty group. "
            "Example: `'(()()) ((())) () ((())()())'` -> `[2, 3, 1, 3]`. Return ONLY valid Python code."
        ),
        "test": (
            "assert parse_nested_parens('(()()) ((())) () ((())()())') == [2, 3, 1, 3]\n"
            "assert parse_nested_parens('() (()) ((())) (((())))') == [1, 2, 3, 4]\n"
        ),
    },
    {
        "id": "HE_009_rolling_max",
        "entry_point": "rolling_max",
        "prompt": (
            "Write a Python function `rolling_max(numbers: list[int]) -> list[int]` that generates a list "
            "of rolling maximum elements found until the given moment in the sequence. Return ONLY valid Python code."
        ),
        "test": (
            "assert rolling_max([]) == []\n"
            "assert rolling_max([1, 2, 3, 2, 3, 4, 2]) == [1, 2, 3, 3, 3, 4, 4]\n"
            "assert rolling_max([4, 3, 2, 1]) == [4, 4, 4, 4]\n"
        ),
    },
    {
        "id": "HE_010_make_palindrome",
        "entry_point": "make_palindrome",
        "prompt": (
            "Write a Python function `make_palindrome(string: str) -> str` that finds the shortest palindrome "
            "that begins with `string` (by finding the longest palindromic suffix of `string` and appending "
            "the reverse of the preceding prefix). Return ONLY valid Python code."
        ),
        "test": (
            "assert make_palindrome('') == ''\n"
            "assert make_palindrome('cat') == 'catac'\n"
            "assert make_palindrome('cata') == 'catac'\n"
            "assert make_palindrome('xyx') == 'xyx'\n"
        ),
    },
    {
        "id": "HE_011_string_xor",
        "entry_point": "string_xor",
        "prompt": (
            "Write a Python function `string_xor(a: str, b: str) -> str` taking two equal-length binary strings "
            "consisting only of `'1'` and `'0'`, performing bitwise XOR, and returning the resulting binary string. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "assert string_xor('010', '110') == '100'\n"
            "assert string_xor('1', '1') == '0'\n"
            "assert string_xor('0101', '0000') == '0101'\n"
        ),
    },
    {
        "id": "HE_013_greatest_common_divisor",
        "entry_point": "greatest_common_divisor",
        "prompt": (
            "Write a Python function `greatest_common_divisor(a: int, b: int) -> int` that returns the "
            "greatest common divisor of two positive integers `a` and `b`. Return ONLY valid Python code."
        ),
        "test": (
            "assert greatest_common_divisor(3, 7) == 1\n"
            "assert greatest_common_divisor(10, 15) == 5\n"
            "assert greatest_common_divisor(49, 14) == 7\n"
            "assert greatest_common_divisor(144, 60) == 12\n"
        ),
    },
    {
        "id": "HE_025_factorize",
        "entry_point": "factorize",
        "prompt": (
            "Write a Python function `factorize(n: int) -> list[int]` returning the prime factors of integer `n` "
            "(n >= 2) in ascending order, with each prime listed as many times as its multiplicity. "
            "Example: `factorize(70) == [2, 5, 7]`, `factorize(8) == [2, 2, 2]`. Return ONLY valid Python code."
        ),
        "test": (
            "assert factorize(8) == [2, 2, 2]\n"
            "assert factorize(25) == [5, 5]\n"
            "assert factorize(70) == [2, 5, 7]\n"
            "assert factorize(3 * 19 * 19 * 7) == [3, 7, 19, 19]\n"
        ),
    },
    {
        "id": "HE_026_remove_duplicates",
        "entry_point": "remove_duplicates",
        "prompt": (
            "Write a Python function `remove_duplicates(numbers: list[int]) -> list[int]` that removes ALL "
            "elements occurring more than once in `numbers` (keeping only elements with count == 1 in original order). "
            "Example: `[1, 2, 3, 2, 4]` -> `[1, 3, 4]`. Return ONLY valid Python code."
        ),
        "test": (
            "assert remove_duplicates([]) == []\n"
            "assert remove_duplicates([1, 2, 3, 4]) == [1, 2, 3, 4]\n"
            "assert remove_duplicates([1, 2, 3, 2, 4, 3, 5]) == [1, 4, 5]\n"
        ),
    },
    {
        "id": "HE_027_flip_case",
        "entry_point": "flip_case",
        "prompt": (
            "Write a Python function `flip_case(string: str) -> str` that flips lowercase characters to uppercase "
            "and uppercase characters to lowercase. Return ONLY valid Python code."
        ),
        "test": (
            "assert flip_case('') == ''\n"
            "assert flip_case('Hello!') == 'hELLO!'\n"
            "assert flip_case('Model2Metal') == 'mODEL2mETAL'\n"
        ),
    },
    {
        "id": "HE_021_rescale_to_unit",
        "entry_point": "rescale_to_unit",
        "prompt": (
            "Write a Python function `rescale_to_unit(numbers: list[float]) -> list[float]` (given at least two "
            "distinct numbers) applying a linear transform so the smallest becomes 0.0 and largest becomes 1.0. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "res = rescale_to_unit([1.0, 2.0, 3.0, 4.0, 5.0])\n"
            "assert all(abs(a - b) < 1e-6 for a, b in zip(res, [0.0, 0.25, 0.5, 0.75, 1.0]))\n"
            "res2 = rescale_to_unit([2.0, 49.9])\n"
            "assert abs(res2[0] - 0.0) < 1e-6 and abs(res2[1] - 1.0) < 1e-6\n"
        ),
    },
    {
        "id": "HE_043_pairs_sum_to_zero",
        "entry_point": "pairs_sum_to_zero",
        "prompt": (
            "Write a Python function `pairs_sum_to_zero(l: list[int]) -> bool` returning True if there are two "
            "distinct indices `i != j` in `l` such that `l[i] + l[j] == 0`, else False. Return ONLY valid Python code."
        ),
        "test": (
            "assert pairs_sum_to_zero([1, 3, 5, 0]) is False\n"
            "assert pairs_sum_to_zero([1, 3, -2, 1]) is False\n"
            "assert pairs_sum_to_zero([2, 4, -5, 3, 5, 7]) is True\n"
            "assert pairs_sum_to_zero([0, 0]) is True\n"
        ),
    },
    {
        "id": "HE_059_largest_prime_factor",
        "entry_point": "largest_prime_factor",
        "prompt": (
            "Write a Python function `largest_prime_factor(n: int) -> int` returning the largest prime factor "
            "of integer `n > 1` (`n` is not prime). Example: `largest_prime_factor(13195) == 29`. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "assert largest_prime_factor(15) == 5\n"
            "assert largest_prime_factor(27) == 3\n"
            "assert largest_prime_factor(63) == 7\n"
            "assert largest_prime_factor(13195) == 29\n"
        ),
    },
    {
        "id": "HE_069_search_freq",
        "entry_point": "search",
        "prompt": (
            "Write a Python function `search(lst: list[int]) -> int` taking a non-empty list of positive integers "
            "and returning the greatest integer `x > 0` whose frequency in `lst` is greater than or equal to `x` "
            "(or `-1` if no such integer exists). Return ONLY valid Python code."
        ),
        "test": (
            "assert search([4, 1, 2, 2, 3, 1]) == 2\n"
            "assert search([1, 2, 2, 3, 3, 3, 4, 4, 4]) == 3\n"
            "assert search([5, 5, 4, 4, 4]) == -1\n"
        ),
    },
)

FROZEN_GSM8K_PROBES: tuple[dict[str, Any], ...] = (
    {"id": "GSM_01", "q": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? End with `#### <number>`.", "ans": 72},
    {"id": "GSM_02", "q": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn in dollars? End with `#### <number>`.", "ans": 10},
    {"id": "GSM_03", "q": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet? End with `#### <number>`.", "ans": 5},
    {"id": "GSM_04", "q": "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read tomorrow? End with `#### <number>`.", "ans": 42},
    {"id": "GSM_05", "q": "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year (52 weeks)? End with `#### <number>`.", "ans": 624},
    {"id": "GSM_06", "q": "Mark has a garden with flowers. He planted plants of three different colors in it. Ten of them are yellow, and there are 80% more of those in purple. There are only 25% as many green flowers as there are yellow and purple flowers combined. How many flowers does Mark have in his garden? End with `#### <number>`.", "ans": 35},
    {"id": "GSM_07", "q": "Albert is wondering how much pizza he can eat in one day. He buys 2 large pizzas and 2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slices. If he eats it all, how many pieces does he eat that day? End with `#### <number>`.", "ans": 48},
    {"id": "GSM_08", "q": "Ken created a care package to send to his brother, who was away at boarding school. Ken placed a box on a scale, and then he poured into the box enough jelly beans to bring the weight to 2 pounds. Then, he added enough brownies to cause the weight to triple. Next, he added another 2 pounds of jelly beans. And finally, he added enough gummy worms to double the weight once again. What was the final weight of the box of goodies, in pounds? End with `#### <number>`.", "ans": 16},
    {"id": "GSM_09", "q": "Alexis is applying for a new job and bought a new set of business clothes to wear to the interview. She went to a department store with a budget of $200 and spent $30 on a button-up shirt, $46 on suit pants, $38 on a suit coat, $11 on socks, and $18 on a belt. She also purchased a pair of shoes, but lost the receipt for them. She has $16 left from her budget. How much did Alexis pay for the shoes? End with `#### <number>`.", "ans": 41},
    {"id": "GSM_10", "q": "Tina makes $18.00 an hour. If she works more than 8 hours per shift, she is eligible for overtime, which is paid by your hourly wage + 1/2 your hourly wage. If she works 10 hours every day for 5 days, how much money does she make in dollars? End with `#### <number>`.", "ans": 990},
    {"id": "GSM_11", "q": "A deep-sea monster rises from the waters once every hundred years to feast on a ship and sate its hunger. Over three hundred years, it has consumed 847 people. Ships have been built larger over time, so each new ship has twice as many people as the last ship. How many people were on the ship the monster ate in the first hundred years? End with `#### <number>`.", "ans": 121},
    {"id": "GSM_12", "q": "Tobias is buying a new pair of shoes that costs $95. He has been saving up his allowance each month for the past three months. He gets a $5 allowance a month. He also mows lawns and shovels driveways. He charges $15 to mow a lawn and $7 to shovel. After buying the shoes, he has $15 in change. If he mows 4 lawns, how many driveways did he shovel? End with `#### <number>`.", "ans": 5},
    {"id": "GSM_13", "q": "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm? End with `#### <number>`.", "ans": 85},
    {"id": "GSM_14", "q": "Jasper will serve charcuterie at his dinner party. He buys 2 pounds of cheddar cheese for $10, a pound of cream cheese that cost half the price of the cheddar cheese, and a pack of cold cuts that cost twice the price of the cheddar cheese. How much does he spend on the ingredients in dollars? End with `#### <number>`.", "ans": 35},
    {"id": "GSM_15", "q": "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages? End with `#### <number>`.", "ans": 5},
    {"id": "GSM_16", "q": "James creates a media empire. He creates a movie for $2000. Each DVD cost $6 to make. He sells it for 2.5 times that much. He sells 500 movies a day for 5 days a week. How much profit does he make in 20 weeks in dollars? End with `#### <number>`.", "ans": 448000},
    {"id": "GSM_17", "q": "The profit from a business transaction is shared among 2 business partners, Mike and Johnson in the ratio 2:5 respectively. If Johnson got $2500, how much will Mike have after spending some of his share on a shirt that costs $200? End with `#### <number>`.", "ans": 800},
    {"id": "GSM_18", "q": "In a truck, there are 26 pink hard hats, 15 green hard hats, and 24 yellow hard hats. If Carl takes away 4 pink hard hats, and John takes away 6 pink hard hats and twice as many green hard hats as the number of pink hard hats that he took, then calculate the total number of hard hats that remained in the truck. End with `#### <number>`.", "ans": 43},
    {"id": "GSM_19", "q": "It takes Roque two hours to walk to work and one hour to ride his bike to work. Roque walks to and from work three times a week and rides his bike to and from work twice a week. How many hours in total does he take to get to and from work a week? End with `#### <number>`.", "ans": 16},
    {"id": "GSM_20", "q": "Tim rides his bike back and forth to work for each of his 5 workdays. His work is 20 miles away. He also goes for a weekend bike ride of 200 miles. If he can bike at 25 mph how much time does he spend biking a week in hours? End with `#### <number>`.", "ans": 16},
)

FROZEN_LOOP_PROMPTS: tuple[str, ...] = (
    "Explain why Apple Silicon unified memory eliminates PCIe host-to-device transfer bottlenecks during autoregressive token decoding, comparing memory bandwidth bounds with arithmetic intensity.",
    "Write a concise architectural comparison between Multi-Head Latent Attention (MLA) and Grouped-Query Attention (GQA) for 32K context KV cache footprint.",
    "Implement an iterative Python function for topological sorting of a directed acyclic graph using Kahn's algorithm and explain how cycle detection works.",
    "Prove by contradiction that the square root of 2 is irrational, clearly labeling every algebraic step.",
    "Design a JSON schema for an industrial IoT telemetry packet containing sensor ID, monotonic timestamp, calibration status, and three-axis accelerometer readings.",
    "Summarize the thermodynamic cycle of a combined-cycle gas turbine power plant and explain why bottoming steam Rankine stages raise thermal efficiency.",
    "Write a Rust function that parses `key=value` configuration lines while ignoring `#` comments and trimming surrounding whitespace.",
    "Compare B-trees and Log-Structured Merge (LSM) trees under write-heavy versus point-read-heavy storage workloads.",
    "Explain how speculative decoding with a lightweight draft head preserves the exact target model output distribution via rejection sampling.",
    "Derive the closed-form sum of a finite geometric series and state the convergence condition as the number of terms approaches infinity.",
    "Write a SQL query using window functions to compute a 7-day rolling revenue average and rank top-3 products per region.",
    "Describe how TCP congestion control transitions between slow start, congestion avoidance, and fast recovery upon triple duplicate acknowledgments.",
    "Explain the difference between bfloat16 and IEEE 754 float16 exponent/mantissa layouts and when float16 clamping is required.",
    "Write a clean TypeScript generic debounce utility function with TypeScript type annotations and cancellation support.",
    "Outline the biochemical role of CRISPR-Cas9 guide RNA seed sequences in recognizing protospacer adjacent motifs.",
    "Explain how RoPE (Rotary Position Embedding) encodes relative token distances via complex plane rotations of query and key vectors.",
    "Write a C++20 function that merges two sorted `std::vector<int>` sequences in linear time without extra reallocations.",
    "Analyze why per-group symmetric/affine 4-bit weight quantization (group_size=64) outperforms per-tensor quantization on outlier channels.",
    "Describe the Raft consensus protocol leader election timer randomization and why split votes resolve quickly.",
    "用简明严谨的中文解释为什么零换页（Zero-Swap）是评估本地大模型真实可用吞吐量的硬性物理红线。",
)

FROZEN_MEDIA_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "p1_typography",
        "kind": "typography",
        "prompt": "Photorealistic courtyard cafe at dusk with a crisp wooden signboard reading 'Model2Metal Lab', warm Edison bulbs, rain-slick cobblestones, 35mm lens.",
    },
    {
        "id": "p2_lighting",
        "kind": "lighting",
        "prompt": "Precision anodized aluminum workbench inside a Swiss optics laboratory, dramatic caustic light refracting through a glass prism onto brushed metal, macro photography.",
    },
    {
        "id": "p3_geometry",
        "kind": "geometry",
        "prompt": "Architectural portrait of an artisan watchmaker inspecting brass gear trains by a sunlit atelier window, sharp geometric symmetry, natural skin texture, 50mm f/1.8.",
    },
)


# ---------------------------------------------------------------------------
# Core Mathematical & Fidelity Evaluation Functions (Pure Stdlib + Optional NumPy Fast-Path)
# ---------------------------------------------------------------------------

def _to_2d_float_rows(arr: Any) -> list[list[float]]:
    if np is not None and isinstance(arr, np.ndarray):
        a = arr[0] if (arr.ndim == 3 and arr.shape[0] == 1) else arr
        if a.ndim != 2:
            raise ValueError(f"Expected 2D logits [T, V], got shape {arr.shape}")
        return a.astype(float).tolist()
    rows = list(arr)
    if len(rows) == 1 and isinstance(rows[0], (list, tuple)) and rows[0] and isinstance(rows[0][0], (list, tuple)):
        rows = list(rows[0])
    if not rows or not isinstance(rows[0], (list, tuple)):
        raise ValueError("Expected non-empty 2D logits [T, V]")
    return [[float(x) for x in r] for r in rows]


def _log_softmax_row(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    log_z = math.log(sum(exps))
    return [(x - m) - log_z for x in row]


def compute_ppl_and_kld_from_logits(
    cand_logits: Any,
    target_ids: Any,
    ref_logits: Any | None = None,
) -> dict[str, float | None]:
    """Compute teacher-forcing Perplexity (`ppl`) and exact Forward KL Divergence (`kld`) vs `ref_logits`."""
    if np is not None:
        c_arr = np.asarray(cand_logits, dtype=np.float32)
        t_arr = np.asarray(target_ids, dtype=np.int64).reshape(-1)
        if c_arr.ndim == 3 and c_arr.shape[0] == 1:
            c_arr = c_arr[0]
        if c_arr.ndim != 2 or c_arr.shape[0] != t_arr.shape[0] or t_arr.shape[0] == 0:
            raise ValueError(f"Invalid logits/targets shape: {c_arr.shape} vs {t_arr.shape}")
        m = np.max(c_arr, axis=-1, keepdims=True)
        shifted = c_arr - m
        log_q = shifted - np.log(np.sum(np.exp(shifted, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)
        idx = np.arange(t_arr.shape[0], dtype=np.int64)
        nll = -float(np.mean(log_q[idx, t_arr], dtype=np.float64))
        ppl = float(math.exp(min(nll, 50.0)))
        kld: float | None = None
        if ref_logits is not None:
            r_arr = np.asarray(ref_logits, dtype=np.float32)
            if r_arr.ndim == 3 and r_arr.shape[0] == 1:
                r_arr = r_arr[0]
            if r_arr.shape != c_arr.shape:
                raise ValueError(f"ref_logits shape {r_arr.shape} != cand_logits shape {c_arr.shape}")
            rm = np.max(r_arr, axis=-1, keepdims=True)
            rsh = r_arr - rm
            log_p = rsh - np.log(np.sum(np.exp(rsh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)
            p = np.exp(log_p, dtype=np.float64)
            kl_per_tok = np.sum(p * (log_p.astype(np.float64) - log_q.astype(np.float64)), axis=-1)
            kld = max(0.0, float(np.mean(kl_per_tok)))
        return {
            "nll": round(nll, 6),
            "ppl": round(ppl, 4),
            "kld": round(kld, 6) if kld is not None else None,
        }

    c_rows = _to_2d_float_rows(cand_logits)
    t_list = [int(x) for x in target_ids]
    if len(c_rows) != len(t_list) or not t_list:
        raise ValueError(f"Sequence length mismatch: {len(c_rows)} vs {len(t_list)}")
    log_q_rows = [_log_softmax_row(r) for r in c_rows]
    nll = -sum(log_q_rows[i][t_list[i]] for i in range(len(t_list))) / len(t_list)
    ppl = math.exp(min(nll, 50.0))
    kld_val: float | None = None
    if ref_logits is not None:
        r_rows = _to_2d_float_rows(ref_logits)
        if len(r_rows) != len(c_rows) or len(r_rows[0]) != len(c_rows[0]):
            raise ValueError("ref_logits shape mismatch")
        kl_sum = 0.0
        for r_row, lq_row in zip(r_rows, log_q_rows):
            lp_row = _log_softmax_row(r_row)
            kl_sum += sum(math.exp(lp) * (lp - lq) for lp, lq in zip(lp_row, lq_row))
        kld_val = max(0.0, kl_sum / len(c_rows))
    return {
        "nll": round(nll, 6),
        "ppl": round(ppl, 4),
        "kld": round(kld_val, 6) if kld_val is not None else None,
    }


def extract_compact_ref_dist(ref_logits: Any, top_k: int = 256) -> dict[str, Any]:
    """Compress `[T, V]` reference logits into Top-K indices + log-probs + residual tail probability mass."""
    if np is not None:
        r_arr = np.asarray(ref_logits, dtype=np.float32)
        if r_arr.ndim == 3 and r_arr.shape[0] == 1:
            r_arr = r_arr[0]
        t_len, vocab = r_arr.shape
        k = min(int(top_k), vocab)
        rm = np.max(r_arr, axis=-1, keepdims=True)
        rsh = r_arr - rm
        log_p = rsh - np.log(np.sum(np.exp(rsh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)
        part_idx = np.argpartition(log_p, -k, axis=-1)[:, -k:]
        rows = np.arange(t_len)[:, None]
        part_vals = log_p[rows, part_idx]
        order = np.argsort(-part_vals, axis=-1)
        top_idx = part_idx[rows, order].astype(np.int32)
        top_logp = part_vals[rows, order].astype(np.float32)
        top_mass = np.sum(np.exp(top_logp.astype(np.float64)), axis=-1)
        tail_mass = np.clip(1.0 - top_mass, 0.0, 1.0).astype(np.float32)
        return {"top_idx": top_idx, "top_logp": top_logp, "tail_mass": tail_mass, "vocab_size": vocab}

    r_rows = _to_2d_float_rows(ref_logits)
    vocab = len(r_rows[0])
    k = min(int(top_k), vocab)
    top_idx_l: list[list[int]] = []
    top_logp_l: list[list[float]] = []
    tail_l: list[float] = []
    for row in r_rows:
        lp = _log_softmax_row(row)
        ranked = sorted(range(vocab), key=lambda i: lp[i], reverse=True)[:k]
        tlp = [lp[i] for i in ranked]
        tm = max(0.0, min(1.0, 1.0 - sum(math.exp(v) for v in tlp)))
        top_idx_l.append(ranked)
        top_logp_l.append(tlp)
        tail_l.append(tm)
    return {"top_idx": top_idx_l, "top_logp": top_logp_l, "tail_mass": tail_l, "vocab_size": vocab}


def compute_kld_against_compact_ref(cand_logits: Any, compact_ref: dict[str, Any]) -> float:
    """Compute Forward KL Divergence `KL(P_ref || Q_cand)` against a compact Top-K + tail reference."""
    vocab = int(compact_ref["vocab_size"][0]) if isinstance(compact_ref["vocab_size"], (list, tuple)) or (np is not None and isinstance(compact_ref["vocab_size"], np.ndarray)) else int(compact_ref["vocab_size"])
    if np is not None:
        c_arr = np.asarray(cand_logits, dtype=np.float32)
        if c_arr.ndim == 3 and c_arr.shape[0] == 1:
            c_arr = c_arr[0]
        cm = np.max(c_arr, axis=-1, keepdims=True)
        csh = c_arr - cm
        log_q = csh - np.log(np.sum(np.exp(csh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)
        top_idx = np.asarray(compact_ref["top_idx"], dtype=np.int64)
        top_logp = np.asarray(compact_ref["top_logp"], dtype=np.float64)
        tail_mass = np.asarray(compact_ref["tail_mass"], dtype=np.float64)
        k = top_idx.shape[1]
        rows = np.arange(c_arr.shape[0])[:, None]
        cand_top_logq = log_q[rows, top_idx].astype(np.float64)
        top_p = np.exp(top_logp)
        kl_head = np.sum(top_p * (top_logp - cand_top_logq), axis=-1)
        rem_count = max(1, vocab - k)
        cand_tail_mass = np.clip(1.0 - np.sum(np.exp(cand_top_logq), axis=-1), 1e-12, 1.0)
        mask = tail_mass > 1e-9
        kl_tail = np.zeros_like(kl_head)
        kl_tail[mask] = tail_mass[mask] * (
            np.log(tail_mass[mask] / rem_count) - np.log(cand_tail_mass[mask] / rem_count)
        )
        return round(max(0.0, float(np.mean(kl_head + kl_tail))), 6)

    c_rows = _to_2d_float_rows(cand_logits)
    top_idx_l = compact_ref["top_idx"]
    top_logp_l = compact_ref["top_logp"]
    tail_l = compact_ref["tail_mass"]
    k = len(top_idx_l[0])
    rem_count = max(1, vocab - k)
    tot = 0.0
    for c_row, idxs, tlps, tmass in zip(c_rows, top_idx_l, top_logp_l, tail_l):
        lq = _log_softmax_row(c_row)
        clq = [lq[i] for i in idxs]
        kl_h = sum(math.exp(lp) * (lp - cq) for lp, cq in zip(tlps, clq))
        ctail = max(1e-12, min(1.0, 1.0 - sum(math.exp(cq) for cq in clq)))
        kl_t = tmass * (math.log(tmass / rem_count) - math.log(ctail / rem_count)) if tmass > 1e-9 else 0.0
        tot += kl_h + kl_t
    return round(max(0.0, tot / len(c_rows)), 6)


_LLAMA_PPL_RE = re.compile(r"(?:Final estimate:\s*PPL\s*=|Mean\s+PPL\(Q\)\s*:)\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_LLAMA_KLD_RE = re.compile(r"(?:Final estimate:\s*KLD\s*=|Mean\s+KLD\s*:)\s*(-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)", re.I)


def parse_llama_perplexity_output(output_text: str) -> dict[str, float | None]:
    """Parse `PPL` and optional `KLD` from `llama-perplexity` output."""
    m_ppl = _LLAMA_PPL_RE.search(output_text or "")
    m_kld = _LLAMA_KLD_RE.search(output_text or "")
    ppl = round(float(m_ppl.group(1)), 4) if m_ppl else None
    kld = round(max(0.0, float(m_kld.group(1))), 6) if m_kld else None
    return {"ppl": ppl, "kld": kld}


def detect_ngram_loop(text: str, n: int = 5, min_repeats: int = 4) -> bool:
    """Return True if `text` contains pathological word/character n-gram repetition loops."""
    cleaned = str(text or "").strip()
    if len(cleaned) < 60:
        return False
    # Tokenize alphanumeric words & CJK characters (excluding standalone punctuation so valid JSON/SQL syntax
    # like `"type": "` across 7 schema fields does not form a synthetic punctuation 5-gram).
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", cleaned.lower())
    if len(tokens) >= n * min_repeats:
        counts: dict[tuple[str, ...], int] = {}
        for idx in range(len(tokens) - n + 1):
            gram = tuple(tokens[idx : idx + n])
            c = counts.get(gram, 0) + 1
            counts[gram] = c
            if c >= min_repeats + 3:
                # Check if repeated occurrences appear in a concentrated tail/cluster
                positions = [
                    j for j in range(len(tokens) - n + 1) if tuple(tokens[j : j + n]) == gram
                ]
                for w in range(len(positions) - min_repeats + 1):
                    span = positions[w + min_repeats - 1] - positions[w]
                    if span <= n * min_repeats * 3:
                        return True
    # Character-level consecutive block repeat check (must contain >=2 alphanumeric words, ignoring Markdown table borders)
    for m_rep in re.finditer(r"(.{20,140}?)\1{3,}", cleaned, flags=re.S):
        blk = m_rep.group(1)
        if len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", blk)) >= 2:
            return True
    return False


def compute_corpus_loop_rate(outputs: list[str], n: int = 5, min_repeats: int = 4) -> float:
    """Compute percentage `[0.0, 100.0]` of responses exhibiting n-gram repetition loops."""
    if not outputs:
        return 0.0
    flagged = sum(1 for out in outputs if detect_ngram_loop(out, n=n, min_repeats=min_repeats))
    return round((flagged / len(outputs)) * 100.0, 2)


def _strip_reasoning_blocks(text: str) -> str:
    """Strip `<think>...</think>`, `<thought>...</thought>`, and `<|thought|>...` blocks from model output."""
    txt = str(text or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<thought>.*?</thought>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<\|thought\|>.*?(?:<\|answer\|>|<\|thought\|>)", "", txt, flags=re.S | re.I)
    if "<|answer|>" in txt:
        txt = txt.split("<|answer|>", 1)[-1]
    return txt.strip()


def extract_python_code(completion: str) -> str:
    """Extract executable Python source from markdown fences or raw function output."""
    txt = _strip_reasoning_blocks(completion)
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if fenced:
        for block in fenced:
            if "def " in block:
                return block.strip()
        return fenced[-1].strip()
    # Fallback if model emitted prose before unfenced `def ...`: slice from first `import ` or `def `
    m_code = re.search(r"(?:^|\n)((?:from\s+\S+\s+import\s+.*\n|import\s+\S+.*\n)*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(.*)", txt, flags=re.S)
    if m_code:
        return m_code.group(1).strip()
    return txt


def evaluate_humaneval_completion(probe: dict[str, str], completion: str, timeout_s: float = 3.0) -> bool:
    """Execute candidate Python solution against the probe's unit assertions in a clean subprocess."""
    code = extract_python_code(completion)
    if not code or f"def {probe['entry_point']}" not in code:
        return False
    harness = f"from typing import *\nimport math\nimport collections\n\n{code}\n\n{probe['test']}\nprint('M2M_HE_OK')\n"
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return res.returncode == 0 and "M2M_HE_OK" in res.stdout
    except Exception:
        return False


def evaluate_gsm8k_completion(probe: dict[str, Any], completion: str) -> bool:
    """Extract final numeric answer from GSM8K completion and verify exact match."""
    txt = _strip_reasoning_blocks(completion)
    if not txt:
        return False
    target = float(probe["ans"])
    for pat in (
        r"####\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"(?:final answer|answer is|total is)\s*[:=]?\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)",
    ):
        matches = re.findall(pat, txt, flags=re.I)
        if matches:
            val = float(matches[-1].replace(",", ""))
            return abs(val - target) < 1e-3
    all_nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", txt)
    if not all_nums:
        return False
    val = float(all_nums[-1].replace(",", ""))
    return abs(val - target) < 1e-3


def compute_retention_pct(cand_pass_pct: float, ref_pass_pct: float) -> float:
    """Compute capability retention `%` relative to higher-precision reference (`[0.0, 100.0]`)."""
    if ref_pass_pct <= 0.0:
        return 0.0
    return round(min(100.0, max(0.0, (cand_pass_pct / ref_pass_pct) * 100.0)), 1)


def build_three_needle_prompt(target_tokens: int, chars_per_token: float = 3.85) -> tuple[str, tuple[str, str, str]]:
    """Construct a deterministic `16K` or `32K` multi-needle haystack prompt with 3 planted passkeys."""
    tag = "16K" if target_tokens <= 20000 else "32K"
    needles = (
        f"M2M-{tag}-ALPHA-7391",
        f"M2M-{tag}-BETA-4826",
        f"M2M-{tag}-GAMMA-9154",
    )
    needle_sentences = (
        f"\n[Telemetry Calibration Note Alpha]: The verified Silicon Gate Alpha registry code is {needles[0]}.\n",
        f"\n[Telemetry Calibration Note Beta]: The verified Silicon Gate Beta registry code is {needles[1]}.\n",
        f"\n[Telemetry Calibration Note Gamma]: The verified Silicon Gate Gamma registry code is {needles[2]}.\n",
    )
    filler_blocks = [
        (
            f"Section {i}: Apple Silicon unified memory controllers schedule cache-coherent read requests across "
            f"16-byte aligned lines while Metal command encoders pipeline tiled matrix-multiply kernels and page-table "
            f"walkers verify zero-swap residency across heterogeneous GPU threadgroups.\n"
        )
        for i in range(1, 2400)
    ]
    target_chars = max(2400, int((target_tokens - 140) * chars_per_token))
    haystack_parts: list[str] = []
    acc = 0
    idx = 0
    while acc < target_chars:
        blk = filler_blocks[idx % len(filler_blocks)]
        haystack_parts.append(blk)
        acc += len(blk)
        idx += 1
    total_blocks = len(haystack_parts)
    pos_a = max(1, int(total_blocks * 0.15))
    pos_b = max(pos_a + 1, int(total_blocks * 0.52))
    pos_c = max(pos_b + 1, min(total_blocks - 1, int(total_blocks * 0.86)))
    haystack_parts.insert(pos_c, needle_sentences[2])
    haystack_parts.insert(pos_b, needle_sentences[1])
    haystack_parts.insert(pos_a, needle_sentences[0])

    question = (
        "\nBased strictly on the technical notes above, list the exact three Silicon Gate registry codes "
        "(Alpha, Beta, and Gamma) in order, separated by commas."
    )
    return "".join(haystack_parts) + question, needles


def evaluate_three_needle_response(needles: tuple[str, ...], response_text: str) -> dict[str, Any]:
    """Count exact passkey hits across the 3 planted needles."""
    txt = str(response_text or "")
    hits = [n for n in needles if n in txt]
    pct = round((len(hits) / max(1, len(needles))) * 100.0, 1)
    return {"hits": len(hits), "total": len(needles), "pct": pct}


# ---------------------------------------------------------------------------
# Image & Video Structural Similarity (SSIM) and Perceptual Distance (LPIPS)
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d_list(size: int = 11, sigma: float = 1.5) -> list[float]:
    mid = (size - 1) / 2.0
    vals = [math.exp(-((i - mid) ** 2) / (2.0 * sigma ** 2)) for i in range(size)]
    s = sum(vals)
    return [v / s for v in vals]


def _convolve2d_separable_list(img2d: list[list[float]], k1d: list[float]) -> list[list[float]]:
    h = len(img2d)
    w = len(img2d[0]) if h else 0
    klen = len(k1d)
    pad = klen // 2
    if h <= 2 * pad or w <= 2 * pad:
        mean_v = sum(sum(r) for r in img2d) / max(1, h * w)
        return [[mean_v]]
    out_w = w - klen + 1
    tmp: list[list[float]] = []
    for r in img2d:
        tmp.append([sum(r[c + j] * k1d[j] for j in range(klen)) for c in range(out_w)])
    out_h = h - klen + 1
    out: list[list[float]] = []
    for r_idx in range(out_h):
        out.append([sum(tmp[r_idx + j][c] * k1d[j] for j in range(klen)) for c in range(out_w)])
    return out


def _normalize_media_tensor_list(img: Any) -> tuple[int, list[list[list[float]]]]:
    """Normalize 2D `[H,W]`, 3D `[H,W,C]`, or 4D `[F,H,W,C]` nested lists."""
    if not isinstance(img, (list, tuple)) or not img:
        raise ValueError("Empty media array")
    first = img[0]
    if not isinstance(first, (list, tuple)):
        raise ValueError("Media array must be at least 2D")
    second = first[0]
    if not isinstance(second, (list, tuple)):
        # 2D [H, W] -> 3D [H, W, 1]
        return 3, [[[float(v)] for v in row] for row in img]
    third = second[0]
    if isinstance(third, (list, tuple)):
        return 4, img  # type: ignore[return-value]
    return 3, [[[float(c) for c in px] for px in row] for row in img]


def compute_ssim(ref_rgb: Any, cand_rgb: Any, data_range: float = 255.0) -> float:
    """Compute canonical Wang et al. (2004) 11x11 Gaussian-window Structural Similarity Index (`[0.0, 1.0]`)."""
    if np is not None:
        a = np.asarray(ref_rgb, dtype=np.float64)
        b = np.asarray(cand_rgb, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"SSIM image shape mismatch: {a.shape} vs {b.shape}")
        if a.ndim == 2:
            a = a[..., None]
            b = b[..., None]
        elif a.ndim == 4:
            vals = [compute_ssim(a[i], b[i], data_range=data_range) for i in range(a.shape[0])]
            return round(float(np.mean(vals)), 4)

        k1d = np.asarray(_gaussian_kernel_1d_list(11, 1.5), dtype=np.float64)
        pad = len(k1d) // 2

        def _conv2d_np(m2d: Any) -> Any:
            if m2d.shape[0] <= 2 * pad or m2d.shape[1] <= 2 * pad:
                return np.array([[float(np.mean(m2d))]], dtype=np.float64)
            t = np.apply_along_axis(lambda r: np.convolve(r, k1d, mode="valid"), axis=1, arr=m2d)
            return np.apply_along_axis(lambda r: np.convolve(r, k1d, mode="valid"), axis=0, arr=t)

        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        ch_scores: list[float] = []
        for ch in range(a.shape[-1]):
            x = a[..., ch]
            y = b[..., ch]
            mu_x = _conv2d_np(x)
            mu_y = _conv2d_np(y)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y
            sig_x2 = _conv2d_np(x * x) - mu_x2
            sig_y2 = _conv2d_np(y * y) - mu_y2
            sig_xy = _conv2d_np(x * y) - mu_xy
            num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
            ssim_map = num / np.maximum(den, 1e-12)
            ch_scores.append(float(np.clip(np.mean(ssim_map), 0.0, 1.0)))
        return round(float(np.mean(ch_scores)), 4)

    ndim_a, la = _normalize_media_tensor_list(ref_rgb)
    ndim_b, lb = _normalize_media_tensor_list(cand_rgb)
    if ndim_a != ndim_b or len(la) != len(lb):
        raise ValueError("SSIM image shape mismatch")
    if ndim_a == 4:
        f_vals = [compute_ssim(la[i], lb[i], data_range=data_range) for i in range(len(la))]
        return round(sum(f_vals) / len(f_vals), 4)

    h = len(la)
    w = len(la[0])
    ch_n = len(la[0][0])
    if len(lb[0]) != w or len(lb[0][0]) != ch_n:
        raise ValueError("SSIM image shape mismatch")
    k1d_l = _gaussian_kernel_1d_list(11, 1.5)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    scores: list[float] = []
    for ch in range(ch_n):
        x2d = [[la[r][c][ch] for c in range(w)] for r in range(h)]
        y2d = [[lb[r][c][ch] for c in range(w)] for r in range(h)]
        xx2d = [[x2d[r][c] * x2d[r][c] for c in range(w)] for r in range(h)]
        yy2d = [[y2d[r][c] * y2d[r][c] for c in range(w)] for r in range(h)]
        xy2d = [[x2d[r][c] * y2d[r][c] for c in range(w)] for r in range(h)]
        mux = _convolve2d_separable_list(x2d, k1d_l)
        muy = _convolve2d_separable_list(y2d, k1d_l)
        exx = _convolve2d_separable_list(xx2d, k1d_l)
        eyy = _convolve2d_separable_list(yy2d, k1d_l)
        exy = _convolve2d_separable_list(xy2d, k1d_l)
        oh, ow = len(mux), len(mux[0])
        s_acc = 0.0
        for r in range(oh):
            for c in range(ow):
                mx2 = mux[r][c] ** 2
                my2 = muy[r][c] ** 2
                mxy = mux[r][c] * muy[r][c]
                sx2 = exx[r][c] - mx2
                sy2 = eyy[r][c] - my2
                sxy = exy[r][c] - mxy
                num = (2.0 * mxy + c1) * (2.0 * sxy + c2)
                den = max(1e-12, (mx2 + my2 + c1) * (sx2 + sy2 + c2))
                s_acc += num / den
        scores.append(max(0.0, min(1.0, s_acc / (oh * ow))))
    return round(sum(scores) / len(scores), 4)


_LPIPS_MODEL_CACHE: dict[str, Any] = {}


def compute_lpips(
    ref_rgb: Any,
    cand_rgb: Any,
    *,
    device: str = "cpu",
    allow_fallback: bool = False,
) -> float:
    """Compute Zhang et al. (2018) AlexNet LPIPS perceptual distance (`>= 0.0`, lower is closer)."""
    if np is not None:
        a = np.asarray(ref_rgb, dtype=np.float32)
        b = np.asarray(cand_rgb, dtype=np.float32)
        if a.shape != b.shape:
            raise ValueError(f"LPIPS image shape mismatch: {a.shape} vs {b.shape}")
        if a.ndim == 4:
            vals = [compute_lpips(a[i], b[i], device=device, allow_fallback=allow_fallback) for i in range(a.shape[0])]
            return round(float(np.mean(vals)), 4)

        try:
            import lpips  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]

            if device not in _LPIPS_MODEL_CACHE:
                loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
                _LPIPS_MODEL_CACHE[device] = loss_fn
            loss_fn = _LPIPS_MODEL_CACHE[device]
            ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0
            tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0
            with torch.no_grad():
                d = float(loss_fn(ta, tb).item())
            return round(max(0.0, d), 4)
        except ImportError:
            if not allow_fallback:
                raise
            an = a / 255.0
            bn = b / 255.0
            l1 = float(np.mean(np.abs(an - bn)))
            gx = float(np.mean(np.abs(np.diff(an, axis=1) - np.diff(bn, axis=1))))
            gy = float(np.mean(np.abs(np.diff(an, axis=0) - np.diff(bn, axis=0))))
            return round(max(0.0, 0.65 * l1 + 0.425 * (gx + gy)), 4)

    if not allow_fallback:
        raise ImportError("PyTorch + lpips (and numpy) required when allow_fallback=False")
    ndim_a, la = _normalize_media_tensor_list(ref_rgb)
    ndim_b, lb = _normalize_media_tensor_list(cand_rgb)
    if ndim_a != ndim_b or len(la) != len(lb):
        raise ValueError("LPIPS image shape mismatch")
    if ndim_a == 4:
        f_vals = [compute_lpips(la[i], lb[i], device=device, allow_fallback=True) for i in range(len(la))]
        return round(sum(f_vals) / len(f_vals), 4)

    h, w, ch_n = len(la), len(la[0]), len(la[0][0])
    l1_acc = 0.0
    gx_acc = 0.0
    gy_acc = 0.0
    for r in range(h):
        for c in range(w):
            for ch in range(ch_n):
                va = la[r][c][ch] / 255.0
                vb = lb[r][c][ch] / 255.0
                l1_acc += abs(va - vb)
                if c + 1 < w:
                    gxa = (la[r][c + 1][ch] - la[r][c][ch]) / 255.0
                    gxb = (lb[r][c + 1][ch] - lb[r][c][ch]) / 255.0
                    gx_acc += abs(gxa - gxb)
                if r + 1 < h:
                    gya = (la[r + 1][c][ch] - la[r][c][ch]) / 255.0
                    gyb = (lb[r + 1][c][ch] - lb[r][c][ch]) / 255.0
                    gy_acc += abs(gya - gyb)
    l1_m = l1_acc / max(1, h * w * ch_n)
    gx_m = gx_acc / max(1, h * max(1, w - 1) * ch_n)
    gy_m = gy_acc / max(1, max(1, h - 1) * w * ch_n)
    return round(max(0.0, 0.65 * l1_m + 0.425 * (gx_m + gy_m)), 4)


# ---------------------------------------------------------------------------
# YAML Card Construction, Non-Destructive Meta Updater & 245-Profile Coverage Audit
# ---------------------------------------------------------------------------

def build_quant_quality_block(model_entry: dict[str, Any]) -> dict[str, Any]:
    """Construct a schema-validated `quant_quality` mapping from a measured model result record."""
    qq: dict[str, Any] = {}
    raw_vars = model_entry.get("variants")
    if isinstance(raw_vars, dict) and raw_vars:
        clean_vars: dict[str, dict[str, Any]] = {}
        for vid, v in raw_vars.items():
            if not isinstance(v, dict):
                continue
            item: dict[str, Any] = {}
            for k in (
                "precision_tier",
                "hf_repo",
                "quantization",
                "ppl_wiki",
                "ppl_code",
                "kld_wiki",
                "kld_code",
                "humaneval_pass_pct",
                "humaneval_retention_pct",
                "gsm8k_pass_pct",
                "gsm8k_retention_pct",
                "ngram_loop_rate",
                "ssim",
                "lpips",
                "passed",
                "summary",
            ):
                if k in v and v[k] is not None:
                    item[k] = sanitize_telemetry_obj(v[k])
            if item.get("precision_tier") not in VALID_PRECISION_TIERS:
                item["precision_tier"] = infer_precision_tier(item)
            clean_vars[str(vid)] = item
        if clean_vars:
            qq["variants"] = clean_vars

    raw_mods = model_entry.get("runtime_modifiers")
    if isinstance(raw_mods, dict) and raw_mods:
        clean_mods: dict[str, dict[str, Any]] = {}
        for mid, m in raw_mods.items():
            if not isinstance(m, dict):
                continue
            m_item: dict[str, Any] = {}
            for k in (
                "kind",
                "match",
                "logit_kld_delta",
                "needle_16k_pct",
                "needle_32k_pct",
                "ssim",
                "lpips",
                "ngram_loop_rate",
                "passed",
                "summary",
            ):
                if k in m and m[k] is not None:
                    m_item[k] = sanitize_telemetry_obj(m[k])
            clean_mods[str(mid)] = m_item
        if clean_mods:
            qq["runtime_modifiers"] = clean_mods

    assert_clean_public_payload(qq, label=f"quant_quality[{model_entry.get('slug', '?')}]")
    return qq


def update_meta_yaml_quant_quality(meta_path: Path, quant_quality_block: dict[str, Any]) -> list[str]:
    """Non-destructively update ONLY `quant_quality` in `meta.yaml`, preserving all existing keys."""
    meta_abs = meta_path.resolve()
    existing = yaml.safe_load(meta_abs.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ValueError(f"{meta_abs}: root must be a YAML mapping")

    updated = dict(existing)
    updated["quant_quality"] = sanitize_telemetry_obj(quant_quality_block)
    assert_clean_public_payload(updated, label=str(meta_abs))

    errs = validate_meta(updated, meta_abs)
    if errs:
        return errs

    rendered = yaml.safe_dump(updated, sort_keys=False, allow_unicode=True, width=110)
    if _HOST_PATH_LEAK_RE.search(rendered):
        return [f"{meta_abs}: rendered YAML contains unsanitized host path"]
    meta_abs.write_text(rendered, encoding="utf-8")
    return []


def audit_repo_quant_quality_coverage(repo_root: Path) -> dict[str, Any]:
    """Verify `quant_quality` presence, `resolve_profile_quant_quality` matching, and Gate 2 floors."""
    records = load_registry(repo_root, include_superseded=True)
    total_models = len(records)
    models_with_qq = 0
    total_profiles = 0
    resolved_profiles = 0
    gate2_required_profiles = 0
    gate2_resolved_profiles = 0
    gate2_missing: list[str] = []
    floor_errors: list[str] = []
    tier_mismatches: list[str] = []
    cross_engine_modifier_collisions: list[str] = []
    unmatched_profiles: list[str] = []

    per_model: dict[str, Any] = {}
    for rec in records:
        has_qq = isinstance(rec.meta.get("quant_quality"), dict) and bool(rec.meta.get("quant_quality"))
        if has_qq:
            models_with_qq += 1
        m_tot = len(rec.profiles)
        m_res = 0
        m_g2_req = 0
        m_g2_ok = 0
        for prof in rec.profiles:
            total_profiles += 1
            pid = str(prof.get("profile_id") or "?")
            pfile = repo_root / str(prof.get("_file") or f"models/{rec.category}/{rec.slug}/profiles/{pid}.yaml")
            pt = infer_precision_tier(prof)
            is_sub4 = pt in ("3bit", "2bit", "sub2bit")
            has_lkv, has_surg = _profile_uses_lossy_kv_or_surgery(prof)
            needs_g2 = is_sub4 or has_lkv or has_surg
            if needs_g2:
                gate2_required_profiles += 1
                m_g2_req += 1

            resolved = resolve_profile_quant_quality(rec.meta, prof) if has_qq else None
            if resolved is not None:
                resolved_profiles += 1
                m_res += 1
                f_errs = _check_quant_quality_floors(rec.category, resolved, pfile)
                floor_errors.extend(f_errs)
                has_var = resolved.get("variant_id") is not None
                has_mod = bool(resolved.get("runtime_modifiers"))
                if has_var and isinstance(resolved.get("variant"), dict):
                    vpt = resolved["variant"].get("precision_tier")
                    if vpt and vpt != pt:
                        tier_mismatches.append(
                            f"{rec.category}/{rec.slug}/{pid}: profile tier '{pt}' != variant '{resolved['variant_id']}' tier '{vpt}'"
                        )
                eng_low = str(prof.get("engine") or "").lower()
                mod_ids = [str(m.get("id") or "") for m in (resolved.get("runtime_modifiers") or []) if isinstance(m, dict)]
                if "omlx" in eng_low and any(m in ("q4_0_kv", "q8_0_kv") for m in mod_ids):
                    cross_engine_modifier_collisions.append(f"{rec.category}/{rec.slug}/{pid}: oMLX profile matched llama.cpp modifier {mod_ids}")
                if "llama.cpp" in eng_low and any(m in ("tq4_kv", "tq8_kv") for m in mod_ids):
                    cross_engine_modifier_collisions.append(f"{rec.category}/{rec.slug}/{pid}: llama.cpp profile matched oMLX modifier {mod_ids}")
                if needs_g2:
                    if (not is_sub4 or has_var) and (not (has_lkv or has_surg) or has_mod) and not f_errs:
                        gate2_resolved_profiles += 1
                        m_g2_ok += 1
                    else:
                        reasons = []
                        if is_sub4 and not has_var:
                            reasons.append(f"missing_variant({pt})")
                        if (has_lkv or has_surg) and not has_mod:
                            reasons.append(f"missing_modifier(lkv={has_lkv},surg={has_surg})")
                        if f_errs:
                            reasons.append("floor_error")
                        gate2_missing.append(f"{rec.category}/{rec.slug}/{pid}: {', '.join(reasons)}")
            else:
                unmatched_profiles.append(f"{rec.category}/{rec.slug}/{pid}")
                if needs_g2:
                    gate2_missing.append(
                        f"{rec.category}/{rec.slug}/{pid}: unresolved (sub4={is_sub4}, lkv={has_lkv}, surg={has_surg})"
                    )

        per_model[rec.slug] = {
            "category": rec.category,
            "has_quant_quality": has_qq,
            "profiles_total": m_tot,
            "profiles_resolved": m_res,
            "gate2_required": m_g2_req,
            "gate2_satisfied": m_g2_ok,
        }

    return {
        "total_models": total_models,
        "models_with_quant_quality": models_with_qq,
        "total_profiles": total_profiles,
        "resolved_profiles": resolved_profiles,
        "gate2_required_profiles": gate2_required_profiles,
        "gate2_satisfied_profiles": gate2_resolved_profiles,
        "gate2_missing": gate2_missing,
        "floor_errors": floor_errors,
        "tier_mismatches": tier_mismatches,
        "cross_engine_modifier_collisions": cross_engine_modifier_collisions,
        "unmatched_profiles": unmatched_profiles,
        "per_model": per_model,
    }


def apply_results_to_repo(results_json: Path, repo_root: Path) -> dict[str, Any]:
    """Populate `quant_quality` across `models/*/*/meta.yaml` from a sanitized measurement JSON."""
    payload = json.loads(results_json.read_text(encoding="utf-8"))
    assert_clean_public_payload(payload, label=str(results_json))
    models_map = payload.get("models")
    if not isinstance(models_map, dict) or not models_map:
        raise ValueError(f"{results_json}: missing non-empty 'models' mapping")

    updated_slugs: list[str] = []
    errors: list[str] = []
    for slug, entry in sorted(models_map.items()):
        if not isinstance(entry, dict):
            continue
        cat = str(entry.get("category") or "").strip()
        meta_path = repo_root / "models" / cat / slug / "meta.yaml"
        if not meta_path.is_file():
            errors.append(f"Missing meta.yaml for {cat}/{slug} at {meta_path}")
            continue
        qq_blk = build_quant_quality_block({**entry, "slug": slug})
        errs = update_meta_yaml_quant_quality(meta_path, qq_blk)
        if errs:
            errors.extend(errs)
        else:
            updated_slugs.append(slug)

    coverage = audit_repo_quant_quality_coverage(repo_root)
    return {
        "updated_models": len(updated_slugs),
        "updated_slugs": updated_slugs,
        "validation_errors": errors,
        "coverage": coverage,
    }


# ---------------------------------------------------------------------------
# Live Bare-Metal Evaluation Helpers (OpenAI Probe Runner, GGUF llama-perplexity, Media Compare)
# ---------------------------------------------------------------------------

def query_openai_chat(
    api_url: str,
    model_id: str,
    prompt: str,
    *,
    api_key: str = "m2m-local-bench",
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    disable_thinking: bool = True,
) -> str:
    """Query an OpenAI-compatible `/v1/chat/completions` endpoint using stdlib `urllib.request`."""
    import urllib.request

    url = api_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = str(msg["reasoning_content"]).strip()
    return content


def run_openai_capability_and_loop_probes(
    api_url: str,
    model_id: str,
    *,
    api_key: str = "m2m-local-bench",
    max_tokens_code: int = 512,
    max_tokens_math: int = 512,
    max_tokens_loop: int = 384,
    run_needles: bool = False,
    chars_per_token: float = 3.85,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Run frozen HumanEval-16, GSM8K-20, 20-prompt loop probe, and optional 16K/32K 3-Needle retrieval."""
    he_hits = 0
    for probe in FROZEN_HUMANEVAL_PROBES:
        out = query_openai_chat(
            api_url,
            model_id,
            probe["prompt"],
            api_key=api_key,
            max_tokens=max_tokens_code,
            temperature=0.0,
            disable_thinking=disable_thinking,
        )
        if evaluate_humaneval_completion(probe, out):
            he_hits += 1
    he_pct = round((he_hits / len(FROZEN_HUMANEVAL_PROBES)) * 100.0, 1)

    gsm_hits = 0
    for probe in FROZEN_GSM8K_PROBES:
        out = query_openai_chat(
            api_url,
            model_id,
            probe["q"],
            api_key=api_key,
            max_tokens=max_tokens_math,
            temperature=0.0,
            disable_thinking=disable_thinking,
        )
        if evaluate_gsm8k_completion(probe, out):
            gsm_hits += 1
    gsm_pct = round((gsm_hits / len(FROZEN_GSM8K_PROBES)) * 100.0, 1)

    loop_outputs: list[str] = []
    for lp in FROZEN_LOOP_PROMPTS:
        out = query_openai_chat(
            api_url,
            model_id,
            lp,
            api_key=api_key,
            max_tokens=max_tokens_loop,
            temperature=0.0,
            disable_thinking=disable_thinking,
        )
        loop_outputs.append(out)
    loop_rate = compute_corpus_loop_rate(loop_outputs)

    result: dict[str, Any] = {
        "humaneval_hits": he_hits,
        "humaneval_total": len(FROZEN_HUMANEVAL_PROBES),
        "humaneval_pass_pct": he_pct,
        "gsm8k_hits": gsm_hits,
        "gsm8k_total": len(FROZEN_GSM8K_PROBES),
        "gsm8k_pass_pct": gsm_pct,
        "loop_prompts_total": len(FROZEN_LOOP_PROMPTS),
        "ngram_loop_rate": loop_rate,
    }

    if run_needles:
        for ctx_tok, key in ((16384, "needle_16k_pct"), (32768, "needle_32k_pct")):
            prompt_n, needles = build_three_needle_prompt(ctx_tok, chars_per_token=chars_per_token)
            resp_n = query_openai_chat(
                api_url,
                model_id,
                prompt_n,
                api_key=api_key,
                max_tokens=160,
                temperature=0.0,
                timeout_s=300.0,
                disable_thinking=disable_thinking,
            )
            result[key] = evaluate_three_needle_response(needles, resp_n)["pct"]

    return result


def run_gguf_perplexity_and_kld(
    llama_bin_dir: Path,
    model_gguf: Path,
    work_dir: Path,
    *,
    ctx_size: int = 192,
    chunks: int = 2,
    kv_type: str = "f16",
    save_kld_base_prefix: str = "",
    kld_base_prefix: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run `llama-perplexity` on frozen WikiText-2 & Code corpora with optional exact logit KLD."""
    work_dir.mkdir(parents=True, exist_ok=True)
    wiki_file = work_dir / "wiki_frozen.txt"
    code_file = work_dir / "code_frozen.txt"
    if not wiki_file.is_file():
        wiki_file.write_text(FROZEN_WIKI_CORPUS + "\n", encoding="utf-8")
    if not code_file.is_file():
        code_file.write_text(FROZEN_CODE_CORPUS + "\n", encoding="utf-8")

    ppl_bin = llama_bin_dir / "llama-perplexity"
    env = {**os.environ, "DYLD_LIBRARY_PATH": str(llama_bin_dir)}
    out_metrics: dict[str, Any] = {}

    for tag, corpus_path in (("wiki", wiki_file), ("code", code_file)):
        cmd = [
            str(ppl_bin),
            "-m",
            str(model_gguf),
            "-f",
            str(corpus_path),
            "-c",
            str(ctx_size),
            "--chunks",
            str(chunks),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            kv_type,
            "-ctv",
            kv_type,
        ]
        if extra_args:
            cmd.extend(extra_args)
        if save_kld_base_prefix:
            base_f = work_dir / f"{save_kld_base_prefix}_{tag}.kld"
            cmd.extend(["--kl-divergence-base", str(base_f)])
        elif kld_base_prefix:
            base_f = work_dir / f"{kld_base_prefix}_{tag}.kld"
            cmd.extend(["--kl-divergence-base", str(base_f), "--kl-divergence"])

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        combined = f"{proc.stdout}\n{proc.stderr}"
        parsed = parse_llama_perplexity_output(combined)
        if parsed["ppl"] is None:
            raise RuntimeError(
                f"llama-perplexity failed on {tag} (rc={proc.returncode}): {sanitize_text(combined[-800:])}"
            )
        out_metrics[f"ppl_{tag}"] = parsed["ppl"]
        if parsed["kld"] is not None:
            out_metrics[f"kld_{tag}"] = parsed["kld"]

    return out_metrics


def compare_media_files(
    ref_paths: list[Path],
    cand_paths: list[Path],
    *,
    device: str = "cpu",
    allow_lpips_fallback: bool = False,
) -> dict[str, Any]:
    """Compare aligned lists of reference and candidate PNG images for mean `ssim` and `lpips`."""
    from PIL import Image  # type: ignore[import-not-found]

    if not ref_paths or len(ref_paths) != len(cand_paths):
        raise ValueError(f"Expected non-empty equal-length image lists, got {len(ref_paths)} vs {len(cand_paths)}")

    ssims: list[float] = []
    lpipss: list[float] = []
    for rp, cp in zip(ref_paths, cand_paths):
        r_img = np.asarray(Image.open(rp).convert("RGB"), dtype=np.float32)
        c_img = np.asarray(Image.open(cp).convert("RGB"), dtype=np.float32)
        if r_img.shape != c_img.shape:
            c_pil = Image.open(cp).convert("RGB").resize((r_img.shape[1], r_img.shape[0]))
            c_img = np.asarray(c_pil, dtype=np.float32)
        ssims.append(compute_ssim(r_img, c_img))
        lpipss.append(compute_lpips(r_img, c_img, device=device, allow_fallback=allow_lpips_fallback))

    return {
        "count": len(ref_paths),
        "ssim_per_sample": [round(x, 4) for x in ssims],
        "lpips_per_sample": [round(x, 4) for x in lpipss],
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _cmd_dump_corpora(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wiki_frozen.txt").write_text(FROZEN_WIKI_CORPUS + "\n", encoding="utf-8")
    (out_dir / "code_frozen.txt").write_text(FROZEN_CODE_CORPUS + "\n", encoding="utf-8")
    (out_dir / "probes_frozen.json").write_text(
        json.dumps(
            {
                "humaneval": list(FROZEN_HUMANEVAL_PROBES),
                "gsm8k": list(FROZEN_GSM8K_PROBES),
                "loop_prompts": list(FROZEN_LOOP_PROMPTS),
                "media_prompts": list(FROZEN_MEDIA_PROMPTS),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"status": "ok", "out_dir": sanitize_text(str(out_dir))}))
    return 0


def _cmd_eval_openai(args: argparse.Namespace) -> int:
    res = run_openai_capability_and_loop_probes(
        args.api_url,
        args.model_id,
        api_key=args.api_key,
        run_needles=args.run_needles,
        disable_thinking=not args.allow_thinking,
    )
    clean = sanitize_telemetry_obj(res)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_gguf_ppl(args: argparse.Namespace) -> int:
    res = run_gguf_perplexity_and_kld(
        Path(args.llama_bin_dir).resolve(),
        Path(args.model_gguf).resolve(),
        Path(args.work_dir).resolve(),
        ctx_size=args.ctx_size,
        chunks=args.chunks,
        kv_type=args.kv_type,
        save_kld_base_prefix=args.save_kld_base_prefix,
        kld_base_prefix=args.kld_base_prefix,
    )
    clean = sanitize_telemetry_obj(res)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_compare_media(args: argparse.Namespace) -> int:
    refs = [Path(p).resolve() for p in args.ref]
    cands = [Path(p).resolve() for p in args.cand]
    res = compare_media_files(
        refs,
        cands,
        device=args.device,
        allow_lpips_fallback=args.allow_lpips_fallback,
    )
    clean = sanitize_telemetry_obj(res)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_apply_results(args: argparse.Namespace) -> int:
    res = apply_results_to_repo(Path(args.results_json).resolve(), Path(args.repo_root).resolve())
    print(json.dumps(sanitize_telemetry_obj(res), ensure_ascii=False, indent=2))
    if (
        res["validation_errors"]
        or res["coverage"]["floor_errors"]
        or res["coverage"]["gate2_missing"]
        or res["coverage"]["tier_mismatches"]
        or res["coverage"]["cross_engine_modifier_collisions"]
    ):
        return 1
    return 0


def _cmd_audit_coverage(args: argparse.Namespace) -> int:
    cov = audit_repo_quant_quality_coverage(Path(args.repo_root).resolve())
    print(json.dumps(sanitize_telemetry_obj(cov), ensure_ascii=False, indent=2))
    if args.strict and (
        cov["floor_errors"]
        or cov["gate2_missing"]
        or cov["tier_mismatches"]
        or cov["cross_engine_modifier_collisions"]
    ):
        return 1
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Model2Metal v2 Two-Layer Weight & Runtime Fidelity Evaluation Suite.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump-corpora", help="Write frozen WikiText-2, Code, HumanEval, GSM8K, Loop, and Media corpora to disk.")
    p_dump.add_argument("--out-dir", default=str(Path(tempfile.gettempdir()) / "m2m_qq_corpora"))
    p_dump.set_defaults(func=_cmd_dump_corpora)

    p_oai = sub.add_parser("eval-openai", help="Run frozen HumanEval, GSM8K, 20-prompt loop, and 16K/32K 3-Needle probes against an OpenAI endpoint.")
    p_oai.add_argument("--api-url", required=True)
    p_oai.add_argument("--model-id", required=True)
    p_oai.add_argument("--api-key", default="m2m-local-bench")
    p_oai.add_argument("--run-needles", action="store_true")
    p_oai.add_argument("--allow-thinking", action="store_true")
    p_oai.add_argument("--out-json", default="")
    p_oai.set_defaults(func=_cmd_eval_openai)

    p_gguf = sub.add_parser("eval-gguf-ppl", help="Run llama-perplexity + KLD on frozen WikiText-2 and Code corpora.")
    p_gguf.add_argument("--llama-bin-dir", required=True)
    p_gguf.add_argument("--model-gguf", required=True)
    p_gguf.add_argument("--work-dir", default=str(Path(tempfile.gettempdir()) / "m2m_qq_work"))
    p_gguf.add_argument("--ctx-size", type=int, default=512)
    p_gguf.add_argument("--chunks", type=int, default=3)
    p_gguf.add_argument("--kv-type", default="f16")
    p_gguf.add_argument("--save-kld-base-prefix", default="")
    p_gguf.add_argument("--kld-base-prefix", default="")
    p_gguf.add_argument("--out-json", default="")
    p_gguf.set_defaults(func=_cmd_eval_gguf_ppl)

    p_med = sub.add_parser("compare-media", help="Compute 3-prompt SSIM & LPIPS between reference and candidate renders.")
    p_med.add_argument("--ref", nargs="+", required=True)
    p_med.add_argument("--cand", nargs="+", required=True)
    p_med.add_argument("--device", default="cpu")
    p_med.add_argument("--allow-lpips-fallback", action="store_true")
    p_med.add_argument("--out-json", default="")
    p_med.set_defaults(func=_cmd_compare_media)

    p_apply = sub.add_parser("apply-results", help="Sanitize, validate, and apply measured quant_quality JSON into models/*/*/meta.yaml.")
    p_apply.add_argument("--results-json", required=True, help="Path to quant_quality_m5u_results.json")
    p_apply.add_argument("--repo-root", default=str(REPO_ROOT), help="Target Model2Metal repository root")
    p_apply.set_defaults(func=_cmd_apply_results)

    p_audit = sub.add_parser("audit-coverage", help="Audit resolve_profile_quant_quality and Gate 2 coverage across all models/profiles.")
    p_audit.add_argument("--repo-root", default=str(REPO_ROOT), help="Target Model2Metal repository root")
    p_audit.add_argument("--strict", action="store_true", help="Exit non-zero if any Gate 2 profile is unresolved or violates floors")
    p_audit.set_defaults(func=_cmd_audit_coverage)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
