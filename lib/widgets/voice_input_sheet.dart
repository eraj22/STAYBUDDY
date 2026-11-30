import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:speech_to_text/speech_to_text.dart' as stt;

import '../theme.dart';
import 'feature_ui.dart';

/// Bottom sheet that listens with the device microphone, shows the live
/// transcript in an editable field, and returns the (possibly edited) text.
/// Returns null when cancelled. Falls back to typing when speech is
/// unavailable (e.g. microphone permission denied).
Future<String?> showVoiceInputSheet(
  BuildContext context, {
  String title = 'Speak your search',
  String hint = 'e.g. "Girls hostel near FAST under 20000 with wifi"',
  String localeId = 'en_US',
  String confirmLabel = 'Search',
}) {
  return showModalBottomSheet<String>(
    context: context,
    isScrollControlled: true,
    backgroundColor: FX.sheet,
    shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
    builder: (_) => _VoiceSheet(title: title, hint: hint, localeId: localeId, confirmLabel: confirmLabel),
  );
}

class _VoiceSheet extends StatefulWidget {
  final String title;
  final String hint;
  final String localeId;
  final String confirmLabel;
  const _VoiceSheet({required this.title, required this.hint, required this.localeId, required this.confirmLabel});

  @override
  State<_VoiceSheet> createState() => _VoiceSheetState();
}

class _VoiceSheetState extends State<_VoiceSheet> {
  final _speech = stt.SpeechToText();
  final _text = TextEditingController();
  bool _listening = false;
  bool _available = true;
  String _status = 'Starting microphone…';

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    try {
      final ok = await _speech.initialize(
        onStatus: (s) {
          if (!mounted) return;
          if (s == 'done' || s == 'notListening') setState(() => _listening = false);
        },
        onError: (e) {
          if (!mounted) return;
          setState(() {
            _listening = false;
            _status = 'Could not hear you (${e.errorMsg}). Tap the mic to retry or type instead.';
          });
        },
      );
      if (!mounted) return;
      if (!ok) {
        setState(() {
          _available = false;
          _status = 'Voice input is not available. Allow microphone access or type your request.';
        });
        return;
      }
      await _listen();
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _available = false;
        _status = 'Voice input is not available on this device. Type your request instead.';
      });
    }
  }

  Future<void> _listen() async {
    setState(() {
      _listening = true;
      _status = 'Listening…';
    });
    await _speech.listen(
      localeId: widget.localeId,
      listenFor: const Duration(seconds: 15),
      pauseFor: const Duration(seconds: 3),
      onResult: (r) {
        if (!mounted) return;
        setState(() {
          _text.text = r.recognizedWords;
          _text.selection = TextSelection.collapsed(offset: _text.text.length);
          if (r.finalResult) _status = 'Edit the text if needed, then continue.';
        });
      },
    );
  }

  @override
  void dispose() {
    _speech.stop();
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: EdgeInsets.fromLTRB(20, 16, 20, 20 + MediaQuery.of(context).viewInsets.bottom),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(width: 40, height: 4, decoration: BoxDecoration(color: FX.border, borderRadius: BorderRadius.circular(4))),
          const SizedBox(height: 14),
          Text(widget.title, style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800, color: FX.text)),
          const SizedBox(height: 16),
          GestureDetector(
            onTap: !_available ? null : (_listening ? () => _speech.stop() : _listen),
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 300),
              width: _listening ? 88 : 76,
              height: _listening ? 88 : 76,
              decoration: BoxDecoration(
                color: _available ? FX.accent : FX.muted,
                shape: BoxShape.circle,
                boxShadow: _listening ? [BoxShadow(color: FX.accent.withValues(alpha: 0.4), blurRadius: 24, spreadRadius: 4)] : null,
              ),
              child: Icon(_listening ? Icons.graphic_eq_rounded : Icons.mic_rounded, color: Colors.white, size: 38),
            ),
          ),
          const SizedBox(height: 10),
          Text(_status, textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub)),
          const SizedBox(height: 14),
          TextField(
            controller: _text,
            minLines: 2,
            maxLines: 4,
            decoration: InputDecoration(hintText: widget.hint, labelText: 'Transcript (editable)'),
          ),
          const SizedBox(height: 14),
          Row(children: [
            Expanded(child: OutlinedButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel'))),
            const SizedBox(width: 12),
            Expanded(
              child: FilledButton(
                style: FilledButton.styleFrom(backgroundColor: FX.button),
                onPressed: () {
                  final value = _text.text.trim();
                  if (value.isEmpty) return;
                  Navigator.pop(context, value);
                },
                child: Text(widget.confirmLabel),
              ),
            ),
          ]),
        ],
      ),
    );
  }
}
