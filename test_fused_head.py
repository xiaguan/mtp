import unittest

import torch
import torch.nn.functional as F

import fused_head
from fused_head import chunked_log_prob, chunked_stats, markov_greedy_path


def dense_reference(hidden, weight, targets, predecessor=None, transition=None):
    logits = hidden @ weight.T
    if predecessor is not None:
        logits = logits + predecessor @ transition.T
    values = logits.float()
    return values.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1), values.argmax(-1)


class ChunkedLogProbTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.rows, self.hidden_size, self.rank, self.vocab = 37, 16, 4, 50
        fused_head.CHUNK_ROWS = 8  # several chunks plus a ragged tail
        self.hidden = torch.randn(self.rows, self.hidden_size, requires_grad=True)
        self.weight = torch.randn(self.vocab, self.hidden_size)
        self.predecessor = torch.randn(self.rows, self.rank, requires_grad=True)
        self.transition = torch.randn(self.vocab, self.rank, requires_grad=True)
        self.targets = torch.randint(0, self.vocab, (self.rows,))

    def tearDown(self) -> None:
        fused_head.CHUNK_ROWS = 2048

    def test_matches_dense_value_and_gradients_with_markov(self) -> None:
        logprob, argmax = chunked_log_prob(
            self.hidden, self.weight, self.targets, self.predecessor, self.transition
        )
        ref_logprob, ref_argmax = dense_reference(
            self.hidden, self.weight, self.targets, self.predecessor, self.transition
        )
        torch.testing.assert_close(logprob, ref_logprob)
        self.assertTrue(torch.equal(argmax, ref_argmax))
        weights = torch.randn(self.rows)
        (logprob * weights).sum().backward()
        grads = [self.hidden.grad.clone(), self.predecessor.grad.clone(), self.transition.grad.clone()]
        for tensor in (self.hidden, self.predecessor, self.transition):
            tensor.grad = None
        (ref_logprob * weights).sum().backward()
        for got, want in zip(grads, [self.hidden.grad, self.predecessor.grad, self.transition.grad]):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)

    def test_plain_head_without_markov(self) -> None:
        logprob, argmax = chunked_log_prob(self.hidden, self.weight, self.targets)
        ref_logprob, ref_argmax = dense_reference(self.hidden, self.weight, self.targets)
        torch.testing.assert_close(logprob, ref_logprob)
        self.assertTrue(torch.equal(argmax, ref_argmax))
        logprob.sum().backward()
        grad = self.hidden.grad.clone()
        self.hidden.grad = None
        ref_logprob.sum().backward()
        torch.testing.assert_close(grad, self.hidden.grad, atol=1e-5, rtol=1e-4)

    def test_frozen_weight_gets_no_gradient_and_stats_are_no_grad(self) -> None:
        self.assertFalse(self.weight.requires_grad)
        logprob, argmax = chunked_stats(self.hidden, self.weight, self.targets)
        self.assertFalse(logprob.requires_grad)
        ref_logprob, _ = dense_reference(self.hidden.detach(), self.weight, self.targets)
        torch.testing.assert_close(logprob, ref_logprob)

    def test_greedy_path_matches_sequential_dense_decode(self) -> None:
        anchors, positions = 5, 6
        hidden = torch.randn(anchors, positions, self.hidden_size)
        anchor_ids = torch.randint(0, self.vocab, (anchors,))
        predecessor_codebook = torch.randn(self.vocab, self.rank)
        path = markov_greedy_path(hidden, self.weight, anchor_ids, predecessor_codebook, self.transition.detach())
        previous = anchor_ids
        expected = []
        for position in range(positions):
            logits = hidden[:, position] @ self.weight.T + F.embedding(previous, predecessor_codebook) @ self.transition.detach().T
            previous = logits.argmax(-1)
            expected.append(previous)
        self.assertTrue(torch.equal(path, torch.stack(expected, -1)))


if __name__ == "__main__":
    unittest.main()
