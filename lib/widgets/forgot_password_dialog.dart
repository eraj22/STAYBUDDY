import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../utils/validators.dart';

/// "Forgot password?" for every login page (student, owner, warden, parent).
/// Step 1 sends a reset code to the email; step 2 takes the code and the new
/// password. Uses the same password rule as sign-up.
Future<void> showForgotPasswordDialog(BuildContext context, {String initialEmail = ''}) {
  return showDialog<void>(
    context: context,
    builder: (_) => _ForgotPasswordDialog(initialEmail: initialEmail),
  );
}

/// The small "Forgot password?" link placed under each password field.
class ForgotPasswordLink extends StatelessWidget {
  const ForgotPasswordLink({super.key, required this.emailController});
  final TextEditingController emailController;

  @override
  Widget build(BuildContext context) {
    final email = emailController.text.trim();
    return Center(
      child: TextButton(
        onPressed: () => showForgotPasswordDialog(context, initialEmail: email.contains('@') ? email : ''),
        child: Text('Forgot password?', style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 13, fontWeight: FontWeight.w700)),
      ),
    );
  }
}

class _ForgotPasswordDialog extends StatefulWidget {
  const _ForgotPasswordDialog({required this.initialEmail});
  final String initialEmail;

  @override
  State<_ForgotPasswordDialog> createState() => _ForgotPasswordDialogState();
}

class _ForgotPasswordDialogState extends State<_ForgotPasswordDialog> {
  late final TextEditingController _email = TextEditingController(text: widget.initialEmail);
  final _code = TextEditingController();
  final _password = TextEditingController();
  final _confirm = TextEditingController();
  bool _codeSent = false;
  bool _busy = false;
  bool _hide = true;
  String? _error;
  String? _info;

  @override
  void dispose() {
    _email.dispose();
    _code.dispose();
    _password.dispose();
    _confirm.dispose();
    super.dispose();
  }

  Future<void> _send() async {
    final problem = Validators.email(_email.text);
    if (problem != null) return setState(() => _error = problem);
    setState(() { _busy = true; _error = null; });
    try {
      final result = await Api().requestPasswordReset(_email.text.trim());
      if (!mounted) return;
      setState(() {
        _codeSent = true;
        _info = result['message']?.toString() ?? 'A reset code has been sent to your email.';
      });
    } catch (e) {
      if (mounted) setState(() => _error = e.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _reset() async {
    final code = _code.text.replaceAll(RegExp(r'[\s-]'), '');
    String? problem;
    if (code.length != 8) problem = 'Enter the 8-character code from the email';
    problem ??= Validators.password(_password.text);
    if (problem == null && _password.text != _confirm.text) problem = 'Passwords do not match';
    if (problem != null) return setState(() => _error = problem);
    setState(() { _busy = true; _error = null; });
    try {
      final result = await Api().confirmPasswordReset(code, _password.text);
      if (!mounted) return;
      Navigator.pop(context);
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(
        backgroundColor: AppTheme.teal,
        content: Text(result['message']?.toString() ?? 'Password changed. Please sign in with your new password.'),
      ));
    } catch (e) {
      if (mounted) setState(() => _error = e.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  InputDecoration _decoration(String label, IconData icon, {Widget? suffix, String? helper}) => InputDecoration(
        labelText: label,
        helperText: helper,
        helperMaxLines: 2,
        prefixIcon: Icon(icon, size: 20),
        suffixIcon: suffix,
      );

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: Text(_codeSent ? 'Enter reset code' : 'Forgot password?'),
      content: SizedBox(
        width: 360,
        child: SingleChildScrollView(
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            if (!_codeSent) ...[
              Text('Enter the email you sign in with. We will email you a reset code.', style: GoogleFonts.dmSans(fontSize: 13)),
              const SizedBox(height: 12),
              TextField(controller: _email, keyboardType: TextInputType.emailAddress, decoration: _decoration('Email address', Icons.mail_outline_rounded)),
            ] else ...[
              if (_info != null) Text(_info!, style: GoogleFonts.dmSans(fontSize: 13)),
              const SizedBox(height: 12),
              TextField(
                controller: _code,
                textCapitalization: TextCapitalization.characters,
                inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[A-Za-z0-9-]')), LengthLimitingTextInputFormatter(9)],
                decoration: _decoration('Reset code (XXXX-XXXX)', Icons.pin_outlined),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _password,
                obscureText: _hide,
                decoration: _decoration('New password', Icons.lock_outline_rounded,
                    helper: Validators.passwordHint,
                    suffix: IconButton(icon: Icon(_hide ? Icons.visibility_outlined : Icons.visibility_off_outlined), onPressed: () => setState(() => _hide = !_hide))),
              ),
              const SizedBox(height: 10),
              TextField(controller: _confirm, obscureText: _hide, decoration: _decoration('Confirm new password', Icons.lock_outline_rounded)),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton(onPressed: _busy ? null : _send, child: const Text('Send the code again')),
              ),
            ],
            if (_error != null) ...[
              const SizedBox(height: 10),
              Text(_error!, style: GoogleFonts.dmSans(color: Colors.red.shade300, fontSize: 13, fontWeight: FontWeight.w600)),
            ],
          ]),
        ),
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
          onPressed: _busy ? null : (_codeSent ? _reset : _send),
          style: ElevatedButton.styleFrom(minimumSize: const Size(0, 44), padding: const EdgeInsets.symmetric(horizontal: 22), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14))),
          child: Text(_busy ? 'Please wait…' : (_codeSent ? 'Change password' : 'Send code'), maxLines: 1, softWrap: false),
        ),
      ],
    );
  }
}
