import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../routes.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'admin_shell_screen.dart';

/// Admin sign-in (use case A-1). Only accounts with role `admin` may continue.
class AdminLoginScreen extends StatefulWidget {
  const AdminLoginScreen({super.key, this.resume = false});

  /// True when the app reopened with a saved session: the screen signs the
  /// user straight back in instead of asking for the password again.
  final bool resume;

  @override
  State<AdminLoginScreen> createState() => _AdminLoginScreenState();
}

class _AdminLoginScreenState extends State<AdminLoginScreen> {
  final _email = TextEditingController();
  final _password = TextEditingController();
  bool _loading = false;
  bool _obscure = true;

  @override
  void initState() {
    super.initState();
    if (widget.resume) {
      WidgetsBinding.instance.addPostFrameCallback((_) async {
        final saved = await AuthStore.getUser();
        if (!mounted) return;
        _email.text = saved?['email']?.toString() ?? '';
        _password.text = 'saved-session';
        Api.resumeSavedSession = true;
        await _login();
        Api.resumeSavedSession = false;
        if (mounted) _password.clear();
      });
    }
  }

  @override
  void dispose() {
    _email.dispose();
    _password.dispose();
    super.dispose();
  }

  Future<void> _login() async {
    if (_email.text.trim().isEmpty || _password.text.isEmpty) {
      showSnack(context, 'Enter your admin email and password.', error: true);
      return;
    }
    setState(() => _loading = true);
    try {
      final data = await Api().login(_email.text, _password.text);
      final role = (data['user'] is Map) ? data['user']['role']?.toString() : null;
      if (role != 'admin') {
        await Api().logout();
        throw Exception('This account is not a StayBuddy administrator.');
      }
      if (!mounted) return;
      Navigator.pushReplacement(context, MaterialPageRoute(builder: (_) => const AdminShellScreen()));
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return FeatureBackdrop(
      child: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(22),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 420),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Align(
                    alignment: Alignment.centerLeft,
                    child: IconButton.filledTonal(
                      style: IconButton.styleFrom(backgroundColor: const Color(0x33FFFFFF)),
                      icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                      onPressed: () => Navigator.pushReplacementNamed(context, Routes.role),
                    ),
                  ),
                  const SizedBox(height: 18),
                  Text('Welcome\nBack!', style: GoogleFonts.playfairDisplay(fontSize: 34, height: 1.05, fontWeight: FontWeight.w700, color: Colors.white)),
                  const SizedBox(height: 6),
                  Text('Sign in to verify hostels and keep StayBuddy safe', style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub)),
                  const SizedBox(height: 22),
                  Container(
                    padding: const EdgeInsets.all(18),
                    decoration: BoxDecoration(
                      color: const Color(0xB0003030),
                      borderRadius: BorderRadius.circular(24),
                      border: Border.all(color: const Color(0xFF2D6966)),
                    ),
                    child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                  Row(children: [
                    Container(
                      width: 42,
                      height: 42,
                      decoration: BoxDecoration(color: const Color(0x1F4ED2AA), borderRadius: BorderRadius.circular(13)),
                      child: const Icon(Icons.admin_panel_settings_rounded, color: FX.accent),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text('Admin Login', style: GoogleFonts.playfairDisplay(fontSize: 20, fontWeight: FontWeight.w700, color: Colors.white)),
                        Text('Platform administration', style: GoogleFonts.dmSans(fontSize: 11, color: FX.sub)),
                      ]),
                    ),
                  ]),
                  const SizedBox(height: 18),
                  TextField(
                    controller: _email,
                    keyboardType: TextInputType.emailAddress,
                    decoration: const InputDecoration(labelText: 'Admin email', prefixIcon: Icon(Icons.email_outlined)),
                  ),
                  const SizedBox(height: 14),
                  TextField(
                    controller: _password,
                    obscureText: _obscure,
                    onSubmitted: (_) => _login(),
                    decoration: InputDecoration(
                      labelText: 'Password',
                      prefixIcon: const Icon(Icons.lock_outline_rounded),
                      suffixIcon: IconButton(
                        icon: Icon(_obscure ? Icons.visibility_off_outlined : Icons.visibility_outlined),
                        onPressed: () => setState(() => _obscure = !_obscure),
                      ),
                    ),
                  ),
                  const SizedBox(height: 22),
                  SizedBox(
                    height: 52,
                    child: FilledButton(
                      style: FilledButton.styleFrom(backgroundColor: FX.button, shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14))),
                      onPressed: _loading ? null : _login,
                      child: _loading
                          ? const SizedBox(width: 22, height: 22, child: CircularProgressIndicator(strokeWidth: 2.4, color: Colors.white))
                          : Text('Sign in', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w700)),
                    ),
                  ),
                    ]),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
