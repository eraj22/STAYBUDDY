import 'package:flutter/material.dart';

import '../api.dart';
import '../utils/validators.dart';

/// Change the signed-in user's password (any role). Uses the same strength
/// rule as sign-up: 8+ characters with letters and numbers.
Future<void> showChangePasswordDialog(BuildContext context) {
  return showDialog<void>(context: context, builder: (_) => const _ChangePasswordDialog());
}

class _ChangePasswordDialog extends StatefulWidget {
  const _ChangePasswordDialog();

  @override
  State<_ChangePasswordDialog> createState() => _ChangePasswordDialogState();
}

class _ChangePasswordDialogState extends State<_ChangePasswordDialog> {
  final _current = TextEditingController();
  final _next = TextEditingController();
  final _confirm = TextEditingController();
  bool _busy = false;
  bool _hide = true;
  String? _error;

  @override
  void dispose() {
    _current.dispose();
    _next.dispose();
    _confirm.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    final problem = _current.text.isEmpty
        ? 'Enter your current password'
        : Validators.password(_next.text) ?? (_next.text != _confirm.text ? 'The new passwords do not match' : null);
    if (problem != null) return setState(() => _error = problem);
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await Api().changePassword(_current.text, _next.text);
      if (!mounted) return;
      Navigator.pop(context);
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Password changed.')));
    } catch (e) {
      if (mounted) setState(() => _error = e.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  InputDecoration _dec(String label, {String? helper}) => InputDecoration(
        labelText: label,
        helperText: helper,
        helperMaxLines: 2,
        suffixIcon: IconButton(
          icon: Icon(_hide ? Icons.visibility_off_outlined : Icons.visibility_outlined),
          onPressed: () => setState(() => _hide = !_hide),
        ),
      );

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Change password'),
      content: SingleChildScrollView(
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          TextField(controller: _current, obscureText: _hide, decoration: _dec('Current password')),
          const SizedBox(height: 10),
          TextField(controller: _next, obscureText: _hide, decoration: _dec('New password', helper: Validators.passwordHint)),
          const SizedBox(height: 10),
          TextField(controller: _confirm, obscureText: _hide, decoration: _dec('Confirm new password'), onSubmitted: (_) => _save()),
          if (_error != null) ...[
            const SizedBox(height: 10),
            Text(_error!, style: TextStyle(color: Colors.red.shade700, fontWeight: FontWeight.w600)),
          ],
        ]),
      ),
      // Cancel at the bottom-left, the main action at the bottom-right.
      actionsAlignment: MainAxisAlignment.spaceBetween,
      actionsPadding: const EdgeInsets.fromLTRB(24, 4, 24, 20),
      actions: [
        TextButton(
          onPressed: _busy ? null : () => Navigator.pop(context),
          style: TextButton.styleFrom(minimumSize: const Size(0, 44), padding: const EdgeInsets.symmetric(horizontal: 16)),
          child: const Text('Cancel', maxLines: 1, softWrap: false),
        ),
        ElevatedButton(
          onPressed: _busy ? null : _save,
          style: ElevatedButton.styleFrom(minimumSize: const Size(0, 44), padding: const EdgeInsets.symmetric(horizontal: 22), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14))),
          child: Text(_busy ? 'Saving…' : 'Change password', maxLines: 1, softWrap: false),
        ),
      ],
    );
  }
}
