import 'package:flutter/material.dart';

import '../screens/chatbot_screen.dart';
import '../theme.dart';

/// Round 19: the robot "AI assistant" shortcut used on every dashboard
/// (same look as the one on the parent dashboard).
class AssistantIconButton extends StatelessWidget {
  final String tooltip;
  const AssistantIconButton({super.key, this.tooltip = 'AI assistant'});

  static const _teal = AppTheme.teal;
  static const _mint = AppTheme.tealMint;

  @override
  Widget build(BuildContext context) {
    return Tooltip(
      message: tooltip,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => const ChatbotScreen())),
          borderRadius: BorderRadius.circular(18),
          child: Container(
            width: 37,
            height: 37,
            decoration: BoxDecoration(
              color: _teal.withOpacity(.26),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: _mint.withOpacity(.30)),
            ),
            child: const Icon(Icons.smart_toy_outlined, color: _mint, size: 20),
          ),
        ),
      ),
    );
  }
}
