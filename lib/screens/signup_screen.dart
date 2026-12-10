import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import '../api.dart';
import '../theme.dart';
import '../utils/validators.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import 'discover_hostel_home_page.dart';

class SignupScreen extends StatefulWidget {
  const SignupScreen({super.key});

  @override
  State<SignupScreen> createState() => _SignupScreenState();
}

class _SignupScreenState extends State<SignupScreen>
    with SingleTickerProviderStateMixin {
  bool _obscurePassword = true;
  bool _obscureConfirm = true;
  bool _loading = false;
  String? _gender; // 'male' or 'female'

  final _nameCtrl = TextEditingController();
  final _emailCtrl = TextEditingController();
  final _passwordCtrl = TextEditingController();
  final _confirmCtrl = TextEditingController();

  late final AnimationController _controller;
  late final Animation<double> _slide;
  late final Animation<double> _fade;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 800),
    );
    _fade = CurvedAnimation(
      parent: _controller,
      curve: const Interval(0.2, 1.0, curve: Curves.easeOut),
    );
    _slide = Tween<double>(begin: 60, end: 0).animate(
      CurvedAnimation(
        parent: _controller,
        curve: const Interval(0.2, 1.0, curve: Curves.easeOutCubic),
      ),
    );
    _controller.forward();
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    _emailCtrl.dispose();
    _passwordCtrl.dispose();
    _confirmCtrl.dispose();
    _controller.dispose();
    super.dispose();
  }

  Future<void> _createAccount() async {
    final name = _nameCtrl.text.trim();
    final email = _emailCtrl.text.trim();
    final password = _passwordCtrl.text;
    final confirm = _confirmCtrl.text;

    if (name.isEmpty || email.isEmpty || password.isEmpty || confirm.isEmpty) {
      _showMessage('Please fill in all fields.', error: true);
      return;
    }
    final problem = Validators.personName(name, label: 'Full name') ??
        Validators.email(email) ??
        Validators.password(password);
    if (problem != null) {
      _showMessage(problem, error: true);
      return;
    }
    if (_gender == null) {
      _showMessage('Please choose Male or Female.', error: true);
      return;
    }
    if (password != confirm) {
      _showMessage('Passwords do not match.', error: true);
      return;
    }

    setState(() => _loading = true);
    try {
      final data = await Api().register(
        name,
        email,
        password,
        role: 'student',
        gender: _gender,
      );

      if (!mounted) return;
      final user = data['user'];
      if (user is! Map || user['role']?.toString() != 'student') {
        throw Exception('Resident account was not returned by the server.');
      }

      Navigator.pushReplacement(
        context,
        MaterialPageRoute(
          builder: (_) => const DiscoverHostelHomePage(),
        ),
      );
    } catch (e) {
      if (!mounted) return;
      _showMessage(
        e.toString().replaceFirst('Exception: ', ''),
        error: true,
      );
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  void _showMessage(String message, {bool error = false}) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: error ? Colors.red.shade700 : AppTheme.teal,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        body: VideoBackground(
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: 0.30,
          cardMargin: const EdgeInsets.all(14),
          cardRadius: 32,
          child: SafeArea(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                // Top header. Round 22: steps aside while the keyboard is open
                // (like the Guardian login) so the form gets the room.
                if (MediaQuery.viewInsetsOf(context).bottom == 0) Padding(
                  padding: const EdgeInsets.fromLTRB(24, 16, 24, 0),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      GestureDetector(
                        onTap: () => Navigator.pop(context),
                        child: Container(
                          width: 36,
                          height: 36,
                          decoration: BoxDecoration(
                            color: Colors.white.withOpacity(0.15),
                            shape: BoxShape.circle,
                            border: Border.all(
                                color: Colors.white.withOpacity(0.3)),
                          ),
                          child: const Icon(
                            Icons.arrow_back_rounded,
                            size: 18,
                            color: Colors.white,
                          ),
                        ),
                      ),
                      const SizedBox(height: 16),
                      Text(
                        'Join StayBuddy',
                        style: GoogleFonts.playfairDisplay(
                          fontSize: 32,
                          fontWeight: FontWeight.w700,
                          color: Colors.white,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        'Create your account to start discovering',
                        style: GoogleFonts.dmSans(
                          color: Colors.white.withOpacity(0.6),
                          fontSize: 13,
                        ),
                      ),
                    ],
                  ),
                ),

                // Keep the form card directly below the welcome message.
                SizedBox(height: MediaQuery.viewInsetsOf(context).bottom == 0 ? 28 : 10),

                // Round 18: the form sits below the headline, centred, and
                // scrolls inside the remaining space instead of overlapping it.
                Expanded(
                  child: Align(
                  alignment: Alignment.topCenter,
                  child: SizedBox(
                    width: ResponsiveShell.isWebPreview(context)
                        ? 440
                        : double.infinity,
                    child: AnimatedBuilder(
                      animation: _controller,
                      builder: (_, child) => Transform.translate(
                        offset: Offset(0, _slide.value + _webLift(context)),
                        child: Opacity(opacity: _fade.value, child: child),
                      ),
                      child: Container(
                        width: double.infinity,
                        padding: ResponsiveShell.isWebPreview(context)
                            ? const EdgeInsets.fromLTRB(28, 32, 28, 34)
                            : const EdgeInsets.fromLTRB(26, 22, 26, 28),
                        decoration: BoxDecoration(
                          gradient: LinearGradient(
                            begin: Alignment.topLeft,
                            end: Alignment.bottomRight,
                            colors: [
                              const Color(0xFF064A4D).withOpacity(0.92),
                              const Color(0xFF02282B).withOpacity(0.94),
                            ],
                          ),
                          borderRadius: BorderRadius.circular(28),
                          border: Border.all(
                            color: AppTheme.tealMint.withOpacity(0.25),
                          ),
                        ),
                        child: SingleChildScrollView(
                          keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                          Center(
                            child: Container(
                              width: 40,
                              height: 4,
                              margin: const EdgeInsets.only(bottom: 20),
                              decoration: BoxDecoration(
                                color: AppTheme.tealMint.withOpacity(0.32),
                                borderRadius: BorderRadius.circular(2),
                              ),
                            ),
                          ),
                          Text(
                            'Sign up',
                            style: GoogleFonts.playfairDisplay(
                              fontSize: 24,
                              fontWeight: FontWeight.w700,
                              color: Colors.white,
                            ),
                          ),
                          const SizedBox(height: 20),

                          _buildField(
                            controller: _nameCtrl,
                            hint: 'Full name',
                            icon: Icons.person_outline_rounded,
                            formatters: Validators.nameFormatters,
                          ),
                          SizedBox(height: ResponsiveShell.isWebPreview(context) ? 16 : 12),
                          Row(children: [
                            Expanded(child: _genderChip('male', 'Male', Icons.male_rounded)),
                            const SizedBox(width: 10),
                            Expanded(child: _genderChip('female', 'Female', Icons.female_rounded)),
                          ]),
                          SizedBox(height: ResponsiveShell.isWebPreview(context) ? 16 : 12),
                          _buildField(
                            controller: _emailCtrl,
                            hint: 'Email address',
                            icon: Icons.mail_outline_rounded,
                          ),
                          SizedBox(height: ResponsiveShell.isWebPreview(context) ? 16 : 12),
                          _buildField(
                            controller: _passwordCtrl,
                            hint: 'Password',
                            icon: Icons.lock_outline_rounded,
                            obscure: _obscurePassword,
                            helper: Validators.passwordHint,
                            suffix: IconButton(
                              icon: Icon(
                                _obscurePassword
                                    ? Icons.visibility_outlined
                                    : Icons.visibility_off_outlined,
                                size: 20,
                                color: AppTheme.textMuted,
                              ),
                              onPressed: () => setState(
                                  () => _obscurePassword = !_obscurePassword),
                            ),
                          ),
                          SizedBox(height: ResponsiveShell.isWebPreview(context) ? 16 : 12),
                          _buildField(
                            controller: _confirmCtrl,
                            hint: 'Confirm password',
                            icon: Icons.lock_outline_rounded,
                            obscure: _obscureConfirm,
                            suffix: IconButton(
                              icon: Icon(
                                _obscureConfirm
                                    ? Icons.visibility_outlined
                                    : Icons.visibility_off_outlined,
                                size: 20,
                                color: AppTheme.textMuted,
                              ),
                              onPressed: () => setState(
                                  () => _obscureConfirm = !_obscureConfirm),
                            ),
                          ),

                          const SizedBox(height: 24),

                          Center(child: SizedBox(
                            width: ResponsiveShell.isWebPreview(context) ? 240 : double.infinity,
                            height: 52,
                            child: ElevatedButton(
                              onPressed: _loading ? null : _createAccount,
                              style: ElevatedButton.styleFrom(
                                backgroundColor: AppTheme.teal,
                                foregroundColor: Colors.white,
                                elevation: 0,
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(16),
                                ),
                              ),
                              child: Text(
                                'Create account',
                                style: GoogleFonts.dmSans(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                          )),

                          const SizedBox(height: 18),

                          Row(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              Text(
                                'Already have an account? ',
                                style: GoogleFonts.dmSans(
                                  color: Colors.white.withOpacity(0.64),
                                  fontSize: 13,
                                ),
                              ),
                              GestureDetector(
                                onTap: () => Navigator.pop(context),
                                child: Text(
                                  'Log in',
                                  style: GoogleFonts.dmSans(
                                    color: AppTheme.tealMint,
                                    fontSize: 13,
                                    fontWeight: FontWeight.w700,
                                  ),
                                ),
                              ),
                            ],
                          ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  /// Web view: lift the form so it is not pushed to the bottom of the page.
  /// On wide windows the title sits to its left, so it can move further up.
  double _webLift(BuildContext context) {
    if (!ResponsiveShell.isWebPreview(context)) return 0;
    return 0;
  }

  Widget _genderChip(String value, String label, IconData icon) {
    final selected = _gender == value;
    return InkWell(
      onTap: () => setState(() => _gender = value),
      borderRadius: BorderRadius.circular(14),
      child: Container(
        height: 48,
        decoration: BoxDecoration(
          color: selected ? AppTheme.teal : AppTheme.card,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: selected ? AppTheme.tealMint : AppTheme.border, width: selected ? 1 : 0.5),
        ),
        child: Row(mainAxisAlignment: MainAxisAlignment.center, children: [
          Icon(icon, size: 18, color: selected ? Colors.white : AppTheme.textMuted),
          const SizedBox(width: 6),
          Text(label, style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w700, color: selected ? Colors.white : AppTheme.textPrimary)),
        ]),
      ),
    );
  }

  Widget _buildField({
    required TextEditingController controller,
    required String hint,
    required IconData icon,
    bool obscure = false,
    Widget? suffix,
    String? helper,
    List<TextInputFormatter>? formatters,
  }) {
    final field = _buildFieldBox(controller: controller, hint: hint, icon: icon, obscure: obscure, suffix: suffix, formatters: formatters);
    if (helper == null) return field;
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      field,
      Padding(
        padding: const EdgeInsets.fromLTRB(6, 6, 6, 0),
        child: Text(helper, style: GoogleFonts.dmSans(color: Colors.white.withOpacity(0.6), fontSize: 11)),
      ),
    ]);
  }

  Widget _buildFieldBox({
    required TextEditingController controller,
    required String hint,
    required IconData icon,
    bool obscure = false,
    Widget? suffix,
    List<TextInputFormatter>? formatters,
  }) {
    return Container(
      decoration: BoxDecoration(
        color: AppTheme.card,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: AppTheme.border, width: 0.5),
      ),
      child: TextField(
        controller: controller,
        obscureText: obscure,
        inputFormatters: formatters,
        style: GoogleFonts.dmSans(fontSize: 14, color: AppTheme.textPrimary),
        decoration: InputDecoration(
          hintText: hint,
          hintStyle: GoogleFonts.dmSans(color: AppTheme.textMuted, fontSize: 14),
          prefixIcon: Icon(icon, size: 20, color: AppTheme.textMuted),
          suffixIcon: suffix,
          border: InputBorder.none,
          contentPadding:
              const EdgeInsets.symmetric(horizontal: 16, vertical: 15),
        ),
      ),
    );
  }
}
