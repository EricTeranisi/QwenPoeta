"""Regressão da interface de feedback, sem exigir Ollama ou modelos instalados."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qwen_backend as backend


class Response:
    status_code = 200

    def __init__(self, data=None, chunks=()):
        self.data, self.chunks = data, chunks

    def json(self):
        return self.data

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_lines(self):
        for chunk in self.chunks:
            yield json.dumps(chunk).encode()


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.mode = 'success'
        self.online = True
        self.get_patch = patch('requests.get', side_effect=self.get)
        self.post_patch = patch('requests.post', side_effect=self.post)
        self.get_patch.start()
        self.post_patch.start()
        self.addCleanup(self.get_patch.stop)
        self.addCleanup(self.post_patch.stop)
        self.app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=15).run()
        self.app.radio(key='origem_modelo').set_value('poeta-teste:latest').run()
        self.assertFalse(self.app.exception)

    def get(self, url, **kwargs):
        if not self.online:
            raise requests.ConnectionError('offline')
        return Response({'models': [{'name': name, 'size': 10} for name in
                                    ('poeta-teste:latest', 'poeta-outro:latest')]})

    def post(self, url, **kwargs):
        if url.endswith('/api/show'):
            return Response({'system': 'Escreva poemas em português seguindo este perfil:\nEstrutura do Poema: Verso Livre'})
        self.assertTrue(url.endswith('/api/chat'))
        self.calls.append(copy.deepcopy(kwargs['json']))
        if self.mode == 'connection':
            raise requests.ConnectionError('offline')
        if self.mode == 'error':
            return Response(chunks=[{'error': 'Modelo indisponível'}])
        if self.mode == 'empty':
            return Response(chunks=[{'done': True}])
        chunks = [{'message': {'content': f'Poema versão {len(self.calls)}\nO sol ilumina o mar.'}}]
        if self.mode != 'interrupted':
            chunks.append({'done': True})
        return Response(chunks=chunks)

    def history(self):
        return self.app.session_state['conversas_poetas']['poeta-teste:latest']

    def generate(self):
        self.app.chat_input[0].set_value('Escreva sobre o mar em quatro versos.').run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error, [e.value for e in self.app.error])

    def improve(self, label):
        self.app.button(key=f'melhoria_poeta-teste:latest_{label}').click().run()
        self.assertFalse(self.app.exception)

    def test_buttons_and_successive_revisions(self):
        self.assertFalse([b for b in self.app.button if b.label in backend.MELHORIAS_POEMA])
        self.generate()
        for index, label in enumerate(backend.MELHORIAS_POEMA, start=2):
            previous = self.history()[-1]['content']
            self.improve(label)
            self.assertEqual(len(self.calls), index, 'Um clique deve gerar apenas uma chamada')
            self.assertEqual(len(self.history()), index * 2)
            sent = self.calls[-1]['messages']
            self.assertEqual(sent[0]['content'], 'Escreva sobre o mar em quatro versos.')
            self.assertIn(previous, sent[-1]['content'])
            self.assertIn(backend.MELHORIAS_POEMA[label], sent[-1]['content'])
            self.assertTrue(all(set(m) == {'role', 'content'} for m in sent))
            self.assertFalse(self.app.error)
        self.app.run()
        self.assertEqual(len(self.calls), 6, 'Rerenderizar não deve repetir a geração')

    def test_ratings_are_explicit_editable_and_bound_to_each_poem(self):
        self.generate()
        poem = self.history()[-1]
        identifier = poem['id']

        def save():
            next(b for b in self.app.button if b.label == 'Salvar avaliação').click().run()
            self.assertFalse(self.app.exception)

        save()
        self.assertNotIn('avaliacao', self.history()[-1])
        self.assertTrue(self.app.warning)
        for criterion, score in [('criatividade', 5), ('coerencia', 4), ('adequacao_estilo', 2)]:
            self.app.selectbox(key=f'nota_{identifier}_{criterion}').set_value(score)
        save()
        self.assertEqual(self.history()[-1]['avaliacao'], {
            'criatividade': 5, 'coerencia': 4, 'adequacao_estilo': 2})
        self.assertEqual(len(self.calls), 1)
        self.app.radio(key='origem_modelo').set_value('poeta-outro:latest').run()
        self.app.radio(key='origem_modelo').set_value('poeta-teste:latest').run()
        self.assertEqual(self.app.selectbox(key=f'nota_{identifier}_criatividade').value, 5)
        self.app.selectbox(key=f'nota_{identifier}_criatividade').set_value(3)
        save()
        self.assertEqual(self.history()[-1]['avaliacao']['criatividade'], 3)
        self.app.button(key=f'aplicar_{identifier}').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.calls), 2)
        self.assertIn('Adequação ao estilo solicitado: 2/5. Prioridade alta', self.calls[-1]['messages'][-1]['content'])
        self.assertNotIn('avaliacao', self.history()[-1])
        self.improve('Mais emoção')
        self.assertNotIn('avaliacao', self.history()[-1])
        self.assertEqual(self.history()[1]['avaliacao']['criatividade'], 3)
        self.assertTrue(all(set(m) == {'role', 'content'} for m in self.calls[-1]['messages']))
        next(b for b in self.app.button if b.label == '🗑️ Limpar Conversa').click().run()
        self.generate()
        self.assertNotIn('avaliacao', self.history()[-1])
        self.assertNotEqual(self.history()[-1]['id'], identifier)

    def test_failed_revision_preserves_history_and_can_retry(self):
        self.generate()
        original = copy.deepcopy(self.history())
        for mode in ('connection', 'error', 'empty', 'interrupted'):
            with self.subTest(mode=mode):
                self.mode = mode
                self.improve('Mais emoção')
                self.assertEqual(self.history(), original)
                self.assertTrue(self.app.error)
        self.mode = 'success'
        self.improve('Mais emoção')
        self.assertEqual(len(self.history()), 4)
        self.assertFalse(self.app.error)

    def test_poets_are_isolated_and_clear_removes_buttons(self):
        self.generate()
        self.improve('Melhorar rimas')
        self.app.radio(key='origem_modelo').set_value('poeta-outro:latest').run()
        self.assertFalse([b for b in self.app.button if b.label in backend.MELHORIAS_POEMA])
        self.app.radio(key='origem_modelo').set_value('poeta-teste:latest').run()
        self.assertEqual(len(self.history()), 4)
        next(b for b in self.app.button if b.label == '🗑️ Limpar Conversa').click().run()
        self.assertEqual(self.history(), [])
        self.assertFalse([b for b in self.app.button if b.label in backend.MELHORIAS_POEMA])


class RevisionTest(unittest.TestCase):
    def test_retry_copy_then_accept_changed_poem(self):
        with patch.object(backend, 'stream_chat', side_effect=[iter(['O SOL!']), iter(['A lua nasce.'])]) as stream:
            result = backend.revisar_poema('poeta', [{'role': 'user', 'content': 'Mais emoção'}], 'O sol.')
            self.assertEqual(result, 'A lua nasce.')
            self.assertEqual(stream.call_count, 2)
            self.assertIn('repetiu', stream.call_args.kwargs['messages'][-1]['content'])

    def test_repeated_copy_is_rejected(self):
        with patch.object(backend, 'stream_chat', side_effect=lambda **kwargs: iter(['O sol.'])) as stream:
            with self.assertRaisesRegex(ValueError, 'duas tentativas'):
                backend.revisar_poema('poeta', [], 'O sol.')
            self.assertEqual(stream.call_count, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
