import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../routes.dart';
import '../theme.dart';

/// 10.17: lets a student delete their account, before or after booking.
/// Asks for the password, calls the API, then returns to the login screen.
Future<void> showDeleteAccountDialog(BuildContext context) async {
  final controller = TextEditingController();
  String? error;
  bool busy = false;
  bool hide = true;
  final deleted = await showDialog<bool>(
    context: context,
    barrierDismissible: false,
    builder: (dialogContext) => StatefulBuilder(
      builder: (dialogContext, setState) {
        Future<void> submit() async {
          if (controller.text.isEmpty) {
            setState(() => error = 'Enter your password to confirm');
            return;
          }
          setState(() {
            busy = true;
            error = null;
          });
          try {
            await Api().deleteStudentAccount(controller.text);
            if (dialogContext.mounted) Navigator.pop(dialogContext, true);
          } catch (e) {
            setState(() {
              busy = false;
              error = e.toString().replaceFirst('Exception: ', '');
            });
          }
        }

        return Dialog(
          backgroundColor: AppTheme.dialogBg,
          insetPadding: const EdgeInsets.symmetric(horizontal: 24, vertical: 24),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(20),
            side: BorderSide(color: AppTheme.tealMint.withValues(alpha: .35)),
          ),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(24, 24, 24, 20),
              child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(children: [
                  const Icon(Icons.delete_forever_rounded, color: Color(0xFFFF8A80), size: 26),
                  const SizedBox(width: 10),
                  Text('Delete account', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w800)),
                ]),
                const SizedBox(height: 14),
                Text(
                  'This permanently closes your StayBuddy account. Pending bookings are cancelled, '
                  'your bed (if you live in a hostel) is freed and your parent links are removed. '
                  'Paid rent records are kept by the hostel. If you have unpaid dues, clear them first.',
                  style: GoogleFonts.dmSans(color: const Color(0xFFD7E7E4), fontSize: 14, height: 1.45),
                ),
                const SizedBox(height: 18),
                TextField(
                  controller: controller,
                  obscureText: hide,
                  enabled: !busy,
                  autofocus: true,
                  onSubmitted: (_) => submit(),
                  style: GoogleFonts.dmSans(color: Colors.white, fontSize: 15),
                  decoration: InputDecoration(
                    labelText: 'Your password',
                    labelStyle: GoogleFonts.dmSans(color: const Color(0xFFBED3D0)),
                    filled: true,
                    fillColor: const Color(0xFF0A3C3B),
                    suffixIcon: IconButton(
                      onPressed: () => setState(() => hide = !hide),
                      icon: Icon(hide ? Icons.visibility_rounded : Icons.visibility_off_rounded, color: const Color(0xFFBED3D0)),
                    ),
                    border: OutlineInputBorder(borderRadius: BorderRadius.circular(12), borderSide: BorderSide.none),
                  ),
                ),
                if (error != null) ...[
                  const SizedBox(height: 10),
                  Text(error!, style: GoogleFonts.dmSans(color: const Color(0xFFFF8A80), fontSize: 13.5, fontWeight: FontWeight.w600)),
                ],
                const SizedBox(height: 20),
                Row(mainAxisAlignment: MainAxisAlignment.end, children: [
                  TextButton(
                    onPressed: busy ? null : () => Navigator.pop(dialogContext, false),
                    child: Text('Cancel', style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 15, fontWeight: FontWeight.w700)),
                  ),
                  const SizedBox(width: 10),
                  FilledButton.icon(
                    style: FilledButton.styleFrom(
                      backgroundColor: const Color(0xFFC62828),
                      minimumSize: const Size(170, 46),
                      side: BorderSide.none,
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    ),
                    onPressed: busy ? null : submit,
                    icon: busy
                        ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                        : const Icon(Icons.delete_forever_rounded),
                    label: Text('Delete account', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w700)),
                  ),
                ]),
              ]),
            ),
          ),
        );
      },
    ),
  );
  controller.dispose();
  if (deleted == true && context.mounted) {
    ScaffoldMessenger.maybeOf(context)?.showSnackBar(const SnackBar(content: Text('Your account was deleted.')));
    Navigator.of(context, rootNavigator: true).pushNamedAndRemoveUntil(Routes.login, (_) => false);
  }
}
